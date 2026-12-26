import sys
from pathlib import Path
import xarray as xr
import torch
import argparse
import numpy as np
import pandas as pd
import gc
import json
import shutil

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src import config
from src.cubo_cache import CuboPorVentanas
from src.data.empaquetar_parches import empaquetar_mes, recuperar_estado
from src.features import CALENDAR_FEATURES, IGNITION_FEATURES, RETARDO_VEGETACION
from src.firms import abrir_con_etiqueta
from src.paths import require_free_space

# + RETARDO_VEGETACION: NDVI y LAI de t0 se leen de t0-20 (src.features), y
# el primer dia del mes necesita su vegetacion de hace 20 dias dentro del trozo.
BUFFER_DIAS = config.MODEL_CONFIG['temporal_context'] + 2 + RETARDO_VEGETACION
from src.data.data_prop_improved import create_train_val_test_split, create_year_split, create_spatial_split
from src.data.data_ignition_improved import (create_precomputed_ignition_datasets, create_ignition_datasets,
                                             SoporteDegradado, contrato_actual, contrato_de_parches)
from src.data.preprocessing import compute_derived_features

def variables_necesarias(ds):
    """Nombres a cargar en RAM: todas las estaticas y solo las temporales usadas.

    El chunk se cargaba con `.load()` sobre las 261 variables del datacubo. De
    las 29 con eje temporal solo se usan 18; las otras 11 (FAPAR, LAI, RH_mean,
    RH_range, SWI_005, SWI_010, is_fire, t2m_min y los tres extras de presion)
    ocupaban RAM sin que nadie las leyera. Medido: 46 dias x 29 variables son
    5,8 GB solo de temporales, y la maquina tiene 16 GB con el swap ya cargado.
    La generacion murio por esto, sin excepcion de Python: la mato el sistema.

    Las estaticas se conservan enteras a proposito: son 1,0 GB en total sea cual
    sea el chunk, y filtrarlas arriesga dejar fuera alguna que use el CLC
    dinamico sin que el fallo se note hasta horas despues. [R54]
    """
    temporales = (set(IGNITION_FEATURES) - set(CALENDAR_FEATURES)) | {
        "is_near_fire",     # entra en is_near_fire_lag1
        "is_fire_firms",    # la etiqueta
    }
    return [v for v in ds.data_vars
            if "time" not in ds[v].dims or v in temporales]


def main():
    parser = argparse.ArgumentParser(description="Pre-computar datasets para entrenamiento (Chunked)")
    parser.add_argument("--split", type=str, default="temporal_strict", 
                        choices=["random", "temporal_strict", "spatial"], 
                        help="Estrategia de split: random, temporal_strict (2018-2021 vs 2022), spatial (West vs East)")
    parser.add_argument("--region", type=str, default="east", help="Región de validación para split espacial (default: east)")
    parser.add_argument("--samples_per_year", type=int, default=500, help="Muestras a generar por año/chunk para entrenamiento")
    parser.add_argument("--resume", action="store_true",
                        help="continua una generacion interrumpida en vez de empezar de cero")
    parser.add_argument("--all_fires", action="store_true", help="Si se activa, guarda TODOS los incendios disponibles (sin límite)")
    parser.add_argument("--start_year", type=int, default=2012, help="Año de inicio (default 2012: la etiqueta FIRMS empieza el 2012-01-20)")
    parser.add_argument("--end_year", type=int, default=2024, help="Año de fin para procesar (default: 2024)")
    # Ratios neg/pos por split. Default 2:1 (benchmark-style; SOTA usa 1:1 o ligero desbalance).
    parser.add_argument("--train_ratio", type=float, default=2.0, help="Ratio neg/pos en train (default: 2.0)")
    parser.add_argument("--val_ratio", type=float, default=2.0, help="Ratio neg/pos en val (default: 2.0)")
    parser.add_argument("--test_ratio", type=float, default=2.0, help="Ratio neg/pos en test benchmark (default: 2.0)")
    # Si se activa, genera un split adicional 'test_deployment' con distribución cercana a la real.
    parser.add_argument("--test_deployment_ratio", type=float, default=None,
                        help="Si se define, genera un split adicional 'test_deployment' con este ratio (ej. 100.0 para ~deployment real)")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Directorio de salida. Por defecto se deriva de --split y "
                             "--all_fires (patches_temporal_strict_FULL, etc.). Para "
                             "regenerar sin tocar un conjunto existente, dar uno nuevo.")
    parser.add_argument("--sobrescribir", action="store_true",
                        help="Borra el directorio de salida si ya existe. Sin esto (y sin "
                             "--resume) el guion se niega a arrancar sobre uno existente.")
    parser.add_argument("--comprimir", action="store_true",
                        help="Guarda los parches comprimidos sin perdida (~14 %% del tamanyo).")
    parser.add_argument("--cache_cubo", type=str, default=None,
                        help="Directorio local donde descomprimir el cubo por ventanas, para "
                             "no descomprimir 521 dias cada mes. Hasta ~50 GB.")
    parser.add_argument("--trabajadores", type=int, default=1,
                        help="Procesos que descomprimen el cubo (solo con --cache_cubo).")
    parser.add_argument("--tar_dir", type=str, default=None,
                        help="Mueve cada mes terminado a un .tar de este directorio, con el "
                             "estado.json para reanudar con --resume. Pensado para Drive.")
    args = parser.parse_args()

    print(f"🚀 Iniciando pre-computación de datos (CHUNKED MODE)...")
    print(f"   Estrategia de Split: {args.split.upper()}")
    print(f"   Modo 'A TOPE' (All Fires): {args.all_fires}")
    print(f"📂 Datacube Source: {config.DATACUBE_PATH}")
    
    output_dir_base = config.PROCESSED_DIR / f"patches_{args.split}"
    if args.split == "spatial":
        output_dir_base = config.PROCESSED_DIR / f"patches_{args.split}_{args.region}"

    if args.all_fires:
        output_dir_base = config.PROCESSED_DIR / f"patches_{args.split}_FULL"
    if args.out_dir:
        output_dir_base = Path(args.out_dir)
    
    if args.tar_dir:
        if not args.resume and (Path(args.tar_dir) / "estado.json").exists():
            sys.exit(f"❌ {args.tar_dir} ya tiene una generacion. Continuala con --resume "
                     f"o usa un --tar_dir nuevo.")
        if args.resume:
            recuperar_estado(output_dir_base, args.tar_dir)

    # Un parche son 1,69 MB (36 canales x 3 pasos x 64x64 float32) y esto genera
    # decenas de miles. Comprobarlo AHORA y no a las diez horas: el disco interno
    # tiene 2,6 GB libres, asi que un IBERFIRE_PROCESSED_DIR mal puesto o un disco
    # externo sin montar reventaria a mitad. [R26]
    #
    # El margen de 60 GB era una estimacion hecha cuando el tope por mes seguia
    # activo. Medido ya sin tope: 2019 da 8.499 parches = 14,4 GB en un solo anyo,
    # asi que 2009-2024 pide del orden de 230 GB. Un guardia de 60 GB habria dejado
    # arrancar un trabajo de 24 h que muere con el disco lleno a mitad. [R45]
    # Al reanudar ya hay parte escrita: exigir otra vez los 260 GB enteros
    # impediria terminar una generacion que si cabe. Se pide un margen.
    # Reanudar con otro codigo mezclaria dos politicas de relleno o de CLC en el
    # mismo conjunto. Va antes del espacio: si no se reanuda, da igual si cabe.
    if args.resume and (output_dir_base / "estado.json").exists() \
            and contrato_de_parches(output_dir_base) != contrato_actual():
        sys.exit(f"❌ {output_dir_base} se empezo con {contrato_de_parches(output_dir_base)} "
                 f"y el codigo de hoy genera {contrato_actual()}: no se reanuda "
                 f"encima. Usa un --out_dir nuevo.")
    # Comprimidos son ~25 GB, y con --tar_dir aqui solo esta el mes en curso.
    gb = 5 if args.tar_dir else 35 if args.comprimir else 260
    require_free_space(min(gb, 20) if args.resume else gb, output_dir_base.parent)

    # Estado para reanudar. Una generacion completa son ~145.000 parches y
    # varias horas; sin esto, cualquier corte (y ya hubo uno por memoria)
    # obliga a repetirlo todo desde 2012. [R55]
    estado_path = output_dir_base / "estado.json"
    meses_hechos, indices_previos = set(), None
    if args.resume and estado_path.exists():
        with open(estado_path) as f:
            est = json.load(f)
        meses_hechos = {tuple(m) for m in est["meses_hechos"]}
        indices_previos = est["indices"]
        print(f"↩️  Reanudando: {len(meses_hechos)} meses ya generados, "
              f"siguiente id train={indices_previos.get('train', 0)}")
    elif args.resume:
        print("↩️  --resume sin estado previo: se genera desde el principio")

    # Limpiar directorio previo para evitar mezclas. Antes se borraba siempre que
    # no hubiera --resume: relanzar el guion para regenerar los negativos de
    # ignicion (semilla por mes) habria borrado el conjunto en el que se apoyan
    # todas las cifras publicadas. Ahora hay que pedirlo. [diagnostico_negativos]
    if not args.resume and output_dir_base.exists():
        if not args.sobrescribir:
            sys.exit(f"❌ {output_dir_base} ya existe. Usa --out_dir con un directorio "
                     f"nuevo, --resume para continuar o --sobrescribir para borrarlo.")
        print(f"🧹 Limpiando directorio de salida: {output_dir_base}")
        shutil.rmtree(output_dir_base)
    output_dir_base.mkdir(parents=True, exist_ok=True)

    # 1. Análisis preliminar de años (Lazy Load)
    try:
        ds_meta = abrir_con_etiqueta(config.DATACUBE_PATH, config.PROCESSED_DIR / 'is_fire_firms.nc')
        all_years = sorted(list(set(pd.to_datetime(ds_meta.time.values).year)))
        print(f"📅 Años disponibles en Datacube: {all_years}")
        # Máscara territorial: sin ella los negativos se muestrean sobre mar y
        # países vecinos, haciendo la clase negativa trivialmente separable. [F-01]
        spain_mask = ds_meta["is_spain"].values > 0.5
        print(f"   Máscara territorial: {spain_mask.sum():,} celdas de {spain_mask.size:,}")
        ds_meta.close()
    except FileNotFoundError:
        print(f"❌ Error: No se encontró el archivo {config.DATACUBE_PATH}")
        sys.exit(1)

    # 2. Definir Configuración de Split Global
    # ---------------------------------------
    # Mapeo de años a qué split pertenecen
    years_map = {}
    
    # Rango de años definido por usuario
    target_years_range = range(args.start_year, args.end_year + 1)
    
    if args.split == "temporal_strict":
        # Estrategia Temporal Estricta Extendida
        # Train: 2008-2020
        # Val: 2021-2022
        # Test: 2023-2024
        
        for y in target_years_range:
            if y <= 2020:
                years_map[y] = 'train'
            elif y <= 2022:
                years_map[y] = 'val'
            else:
                # 2023, 2024 -> Test
                years_map[y] = 'test'
        
    elif args.split == "spatial":
        # Todos los años contribuye a todos los splits (la mascara espacial decide)
        for y in target_years_range:
            years_map[y] = ['train', 'val', 'test'] 
            
    else: # Random
        for y in target_years_range:
            years_map[y] = ['train', 'val', 'test']

    # Contadores globales de índices para no sobreescribir archivos
    global_indices = {'train': 0, 'val': 0, 'test': 0}
    if indices_previos:
        global_indices.update(indices_previos)
    # Ratios por split y deployment split opcional
    balance_ratios = {'train': args.train_ratio, 'val': args.val_ratio, 'test': args.test_ratio}
    include_deployment = args.test_deployment_ratio is not None
    if include_deployment:
        balance_ratios['test_deployment'] = args.test_deployment_ratio
        global_indices['test_deployment'] = 0
        print(f"   🧪 test_deployment split activado (ratio neg/pos={args.test_deployment_ratio})")
    
    # 3. Procesamiento por Años (Chunking)
    # ------------------------------------
    years_to_process = sorted(list(years_map.keys()))
    print(f"✅ Años a procesar: {years_to_process}")
    
    import calendar

    cubo = (CuboPorVentanas(config.DATACUBE_PATH, config.PROCESSED_DIR / 'is_fire_firms.nc',
                            args.cache_cubo, args.trabajadores)
            if args.cache_cubo else None)

    for year in years_to_process:
        print(f"\n⚡ Procesando Año: {year}...")
        
        # Iterar por meses para ahorrar RAM
        for month in range(1, 13):
            # Definir rango del mes actual
            last_day = calendar.monthrange(year, month)[1]
            start_date = f"{year}-{month:02d}-01"
            end_date = f"{year}-{month:02d}-{last_day}"
            
            # Margen antes del inicio del mes. Eran 15 dias fijos, con un
            # comentario que solo repetia el numero. Lo que realmente necesita
            # historia es el contexto temporal del parche (lee t-2..t para
            # predecir t+1) y el shift de un dia de is_near_fire_lag1. Con
            # BUFFER_DIAS = contexto + 2 sobra margen, y el chunk baja de 46 a
            # 35 dias: una cuarta parte menos de RAM. [R54]
            start_dt = pd.to_datetime(start_date)
            buffer_dt = start_dt - pd.Timedelta(days=BUFFER_DIAS)
            buffer_date = str(buffer_dt).split(" ")[0]
            
            if (year, month) in meses_hechos:
                print(f"   ⏭️  {year}-{month:02d} ya generado, saltando.")
                continue

            print(f"   📅 Procesando Mes: {year}-{month:02d} (Buffer desde {buffer_date})")

            try:
                # Lazy load y slice
                ds_full = abrir_con_etiqueta(config.DATACUBE_PATH, config.PROCESSED_DIR / 'is_fire_firms.nc')
                
                # Verificar si buffer existe
                available_start = pd.to_datetime(ds_full.time.values[0])
                available_end = pd.to_datetime(ds_full.time.values[-1])
                
                slice_start = buffer_date
                if pd.to_datetime(buffer_date) < available_start:
                    slice_start = str(available_start).split(" ")[0]
                
                # Si el mes está fuera del rango del dataset, saltar
                if pd.to_datetime(start_date) > available_end:
                     ds_full.close()
                     continue

                # Cargar chunk MENSUAL (+ buffer)
                # -------------------------------------
                print(f"   ⏳ Cargando chunk {slice_start} a {end_date} en memoria RAM...")
                necesarias = variables_necesarias(ds_full)
                if cubo is not None:
                    ds_chunk = cubo.trozo(necesarias, slice_start, end_date)
                else:
                    ds_chunk = (ds_full[necesarias]
                                .sel(time=slice(slice_start, end_date))
                                .load())
                ds_full.close()
                
                if len(ds_chunk.time) == 0:
                     print("   ⚠️ Chunk vacío, saltando.")
                     continue
                
                # 3.2 Feature Engineering (En RAM pequeña)
                print("   🛠️ Calculando features derivadas...")
                # lst_units explicito: con "auto" la unidad se infiere del maximo
                # del CHUNK, asi que meses distintos salian en convenciones
                # distintas, con ~280 unidades de diferencia en el mismo canal.
                # El arreglo vive en preprocessing.py desde V-05 y este llamante
                # no lo honraba. LST esta en K segun src/features.py.
                ds_chunk = compute_derived_features(ds_chunk, lst_units="K")
                
                # 3.3 Generar Datasets para este chunk
                splits_for_year = years_map[year]
                if isinstance(splits_for_year, str): splits_for_year = [splits_for_year]
                
                # Indices válidos (SOLO los del mes actual, sin buffer)
                valid_times = ds_chunk.time.sel(time=slice(start_date, end_date)).values
                valid_indices = [i for i, t in enumerate(ds_chunk.time.values) if t in valid_times]
                
                # El trozo tiene que traer, antes del primer dia del mes, la
                # ventana y el retardo de la vegetacion. Si no, IgnitionDataset
                # repetiria el primer dia del trozo como si fuera el principio
                # del cubo: NDVI de hace 5 dias en vez de 20, sin avisar.
                #
                # Unica excepcion: el cubo llega recortado al periodo de la
                # etiqueta FIRMS (abrir_con_etiqueta), que empieza el 2012-01-20.
                # Ahi no hay historia que traer: esos dias (hasta el 2012-02-10)
                # no pueden ser objetivo y se quitan. Antes se rellenaban
                # repitiendo el primer dia.
                necesarios = config.MODEL_CONFIG['temporal_context'] - 1 + RETARDO_VEGETACION
                if valid_indices and min(valid_indices) < necesarios:
                    recortado = pd.to_datetime(slice_start) > pd.to_datetime(buffer_date)
                    if not recortado:
                        raise RuntimeError(
                            f"El trozo de {year}-{month:02d} trae {min(valid_indices)} dias "
                            f"antes del mes y hacen falta {necesarios} (contexto + retardo "
                            f"de vegetacion). Revisa BUFFER_DIAS.")
                    fuera = sum(i < necesarios for i in valid_indices)
                    valid_indices = [i for i in valid_indices if i >= necesarios]
                    print(f"   ✂️  {fuera} dias sin {necesarios} dias de historia (la etiqueta "
                          f"empieza el {available_start:%Y-%m-%d}): no son objetivo.")

                if len(valid_indices) == 0:
                    print("   ⚠️ Sin índices válidos en este mes.")
                    del ds_chunk
                    gc.collect()
                    continue

                current_splits = {'train': [], 'val': [], 'test': []}
                if include_deployment:
                    current_splits['test_deployment'] = []
                for split_name in splits_for_year:
                    # Si el split no está en nuestra lista esperada (ej "train_val"), mapearlo o ignorarlo?
                    # Asumimos que years_map devuelve 'train', 'val', 'test'
                    if split_name in current_splits:
                        current_splits[split_name] = [{'time_index': idx, 'split': split_name} for idx in valid_indices]
                    # Espejo: los años de 'test' alimentan también 'test_deployment'
                    if include_deployment and split_name == 'test':
                        current_splits['test_deployment'] = [{'time_index': idx, 'split': 'test_deployment'} for idx in valid_indices]
                
                # 3.4 Generar (O GUARDAR) Datasets
                # -----------------------------------------------
                # Distribuir muestras proporcionalmente (aprox 500/12 por mes si es random, o todo si es a tope)
                # Si es ALL FIRES, el limite no importa.
                # Si es fixed samples, dividimos entre 12.
                # Con --all_fires no hay tope: 0 significa "sin cap" (ver
                # _generate_spatial_samples). Antes se pasaba siempre el limite por
                # mes, asi que --all_fires solo quitaba max_fires_per_day y el corte
                # total seguia tirando hasta el 75% de las muestras — y tiraba MAS
                # cuanto mas fuego habia, sub-representando la temporada. [R44]
                if args.all_fires:
                    samples_train_limit = 0
                    samples_val_limit = 0
                else:
                    samples_train_limit = max(1, args.samples_per_year // 12)
                    samples_val_limit = max(1, (args.samples_per_year // 4) // 12)
                
                # SI ES ALL FIRES, PASAMOS None
                max_fires = None if args.all_fires else 10

                print(f"   🔥 Generando parches Mes {month} (Max Fires: {max_fires})...")
                
                datasets_dict = create_ignition_datasets(
                    ds_chunk, current_splits,
                    samples_train=samples_train_limit,
                    samples_val=samples_val_limit,
                    samples_test=samples_val_limit,
                    balance_ratios=balance_ratios,
                    spatial_masks={k: spain_mask for k in current_splits},
                    max_fires_per_day=max_fires
                )
                
                # Recalcular spatial masks
                if args.split == "spatial":
                     s_split = create_spatial_split(ds_chunk, val_region=args.region, split_ratio=0.2)
                     for key in ('train', 'val', 'test'):
                         if key in datasets_dict:
                             datasets_dict[key].spatial_mask = s_split[key]
                     if 'test_deployment' in datasets_dict:
                         datasets_dict['test_deployment'].spatial_mask = s_split['test']

                # Loop de guardado
                rangos = {}
                for split_name, dataset in datasets_dict.items():
                    split_dir = output_dir_base / split_name
                    split_dir.mkdir(parents=True, exist_ok=True)
                    
                    start_idx = global_indices[split_name]
                    from src.data.data_ignition_improved import precompute_patches
                    
                    res = precompute_patches(dataset, split_dir, start_index=start_idx,
                                             comprimir_x=args.comprimir)
                    # Se avanza por los indices CONSUMIDOS, no por los guardados:
                    # un fallo deja un hueco en la numeracion, y avanzar por
                    # `guardados` haria que el mes siguiente pisara ficheros que
                    # ya existen. [H9]
                    global_indices[split_name] += res["consumidos"]
                    rangos[split_name] = (start_idx, global_indices[split_name])
                
                # Limpiar memoria del MES
                # `dataset` es la variable del bucle de arriba: si no se suelta,
                # el mes siguiente se carga con este todavia en memoria (16 GB
                # de pico en vez de 9).
                del ds_chunk
                del datasets_dict
                dataset = None
                gc.collect()

                # Antes de apuntar el mes: si el .tar falla, el mes se rehace.
                if args.tar_dir:
                    empaquetar_mes(output_dir_base, args.tar_dir, year, month, rangos)

                meses_hechos.add((year, month))
                output_dir_base.mkdir(parents=True, exist_ok=True)
                with open(estado_path, "w") as f:
                    json.dump({"meses_hechos": sorted(meses_hechos),
                               "indices": global_indices,
                               **contrato_actual()}, f)
                if args.tar_dir:
                    shutil.copyfile(estado_path, Path(args.tar_dir) / "estado.json")
                
            except SoporteDegradado:
                # No se captura: si el soporte se esta degradando, seguir
                # generando produce un dataset de tamanyo efectivo desconocido,
                # que es el defecto que este proyecto lleva corrigiendo.
                raise
            except Exception as e:
                # Se para en vez de saltar el mes. Saltarlo dejaba sus parches a
                # medias en indices que el mes siguiente reutiliza: el guardia
                # `if save_path.exists()` los saltaba en silencio y se perdian
                # las muestras del mes siguiente, con el recuento total intacto.
                # Con el disco externo desconectandose, lo normal es que fallen
                # todos los meses restantes. Se reanuda con --resume: el mes
                # fallido se rehace con la misma semilla y da los mismos parches.
                print(f"   ❌ Error procesando mes {year}-{month}: {e}")
                import traceback
                traceback.print_exc()
                sys.exit(f"Parado en {year}-{month:02d}. Reanudar con --resume.")
        
        print(f"   ✅ Año {year} completado.")

    print("\n✨ ¡Pre-computación CHUNKED finalizada con éxito!")
    print(f"   Total Train estimadas:           {global_indices['train']}")
    print(f"   Total Val estimadas:             {global_indices['val']}")
    print(f"   Total Test estimadas:            {global_indices['test']}")
    if include_deployment:
        print(f"   Total Test_deployment estimadas: {global_indices['test_deployment']}")
    
    # Guardar config
    with open(output_dir_base / "split_config.txt", "w") as f:
        f.write(f"Split Strategy: {args.split}\n")
        f.write(f"Method: Chunked (Year-by-Year)\n")
        f.write(f"Region: {args.region}\n")

if __name__ == "__main__":
    main()
