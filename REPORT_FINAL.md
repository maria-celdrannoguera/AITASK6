# 6_AI — Robust Deep Learning Watermarking System Resistant to Sequential Watermark Embedding

**Informe final del proyecto**  
Equipo (5 personas): [Nombre 1] · [Nombre 2] · [Nombre 3] · [Nombre 4] · [Nombre 5]  
Fecha: diciembre de 2026

---

## Resumen ejecutivo

Este proyecto implementa un sistema de **watermarking invisible** capaz de seguir leyendo una primera marca (`msg_1`) después de que se hayan insertado marcas adicionales (`msg_2`, `msg_3`) sobre la misma imagen. El requisito estrella se resuelve con un modelo neuronal compacto que combina una **portadora de espectro ensanchado en subespacios ortogonales por clave** con una **CNN ligera** de refinamiento/codificación y decodificación.

Resultados principales sobre 5 imágenes del split de test de COCO (32 bits por marca):

- **Baseline clásico DWT-DCT-SVD**: buena invisibilidad (PSNR 36,6–41,0 dB), pero tras insertar `msg_2` la exactitud de `msg_1` cae al azar (**0,519**), porque el extractor devuelve únicamente la última marca incrustada.
- **Modelo neuronal con claves (ours)**: tras insertar `msg_2` y `msg_3` mantiene **Acc(msg_1) = 1,000** y **Acc(última) = 1,000**, con PSNR de **29,92 dB** (2 ciclos) y **28,18 dB** (3 ciclos).
- Robustez tras 2 ciclos + ataque: **Acc(msg_1) = 1,000** en JPEG q75/q50/q30, ruido gaussiano σ=5/10, scale 0.5, blur, sharpen y regeneración ligera; **0,912** en filtro mediana 5×5.
- Limitaciones medidas: crop+resize agresivo cae a ~0,50 por desalineación de tiles; el modelo no usa GPU obligatoria (funciona en CPU/MPS/GPU) y todos los flujos son reproducibles con un único comando de demo.

---

## 1. Contexto y problema

Los sistemas tradicionales de watermarking aprenden a insertar y recuperar **una** marca. Sin embargo, en escenarios reales una imagen puede volver a distribuirse pasando por plataformas que aplican sus propias marcas de agua o que recomprimen/editan la imagen. El problema central de este proyecto es:

> Insertar Marca A (`msg_1`), después insertar Marca B (`msg_2`) encima en la misma imagen (y opcionalmente un tercer ciclo), y conseguir que el sistema **siga leyendo `msg_1` después de la re-inserción**.

El modelo previo del equipo (checkpoint legacy `hidden_sequential_v3.pth`) se entrenaba solo para recuperar el último mensaje insertado; al aplicar un segundo ciclo, `msg_1` se degradaba hasta ~0,66 de exactitud de bits y caía a ~0,47 tras tres ciclos. Este informe documenta la solución final y su evaluación.

---

## 2. Objetivos y cumplimiento de requisitos

| Requisito de la tarea | Solución implementada | Evidencia / archivo |
|---|---|---|
| Baseline clásico para comparar | DWT-DCT-SVD con payload fijo de 32 bits | `src/baselines/dwt_dct_svd.py`, `scripts/run_week2.py` |
| Modelo CNN compacto Encoder/Decoder | `KeyedEncoder` / `KeyedDecoder` con CNN ligera y portadora por clave | `src/models/sequential_net.py`, `src/models/wrapper.py` |
| Dataset con fallback local/pequeño | Split COCO `train.txt` → `data/samples/` → imágenes sintéticas procedurales | `src/models/train_sequential.py` |
| Entrenamiento secuencial `msg_1 → msg_2` | `img_1 = Enc(img_0,msg_1)` → ataque ligero → `img_2 = Enc(img_1,msg_2)` → ataque final | `src/models/train_sequential.py` |
| Pérdida prioritaria de `msg_1` + trade-off `msg_2` | BCE(msg₁ desde img₂) con peso 1,0; BCE(msg₂) con peso 0,35; ancla 1 ciclo; 3.er ciclo opcional | `src/models/train_sequential.py` |
| Ataques en train/eval (1/2/3 rondas, JPEG, crop/resize, ruido, filtros, regeneración) | Mezcla diferenciable en train y 13 escenarios en eval | `src/models/noise_layers.py`, `src/attacks/pipeline.py` |
| Regeneración con modelo ligero o fallback | Fallback determinista downsample/blur/contraste/ruido; difusión opcional si hay `diffusers`+GPU | `src/attacks/pipeline.py`, `src/attacks/generative.py` |
| Evaluación CSV/JSON + gráficos | 390 filas CSV, resumen JSON, 3 figuras PNG | `scripts/evaluate.py`, `results/` |
| README técnico + comando único demo | Documentación y `python scripts/demo.py` | `README.md`, `scripts/demo.py` |
| Degradable sin GPU/paquetes pesados | Selección automática `cuda > mps > cpu`; sin dependencia de `torchvision` ni `diffusers` | `src/models/wrapper.py`, `src/models/train_sequential.py` |

---

## 3. Baseline clásico: DWT-DCT-SVD

El baseline envuelve la librería `invisible-watermark` con el método `dwtDctSvd` y un mensaje fijo de 32 bits. La imagen se trabaja en formato BGR `uint8`; `insert(image, message)` incrusta la marca y `extract(image)` devuelve los 32 bits recuperados.

- **Fortaleza**: muy buena invisibilidad (PSNR alto) y rapidez (~17,6 ms encode, ~12,8 ms decode en la evaluación).
- **Debilidad clave para este proyecto**: el extractor está diseñado para recuperar la **última** marca insertada. No existen claves ni slots: al insertar `msg_2`, la información de `msg_1` deja de ser recuperable (exactitud ≈ 0,5, equivalente a azar).

---

## 4. Arquitectura propuesta

### 4.1 Idea principal: subespacios ortogonales por clave

Cada marca ocupa un **slot/clave** (`key = 0, 1, 2`). Para cada clave se genera de forma determinista un banco de patrones pseudoaleatorios por tile de 16×16:

- Media cero por canal (para que el brillo/zonas constantes de la imagen no sesguen la detección).
- Norma unitaria por tile y bit.
- Patrones de claves distintas son (aproximadamente) ortogonales.

La inserción para la clave `k` y mensaje `m ∈ {0,1}³²` es:

```text
x_k = clamp( x_{k-1} + A · Σ_j (2·m_j − 1) · P[k, tile(j), j] + R_θ(x_{k-1}, carrier) , 0, 1 )
```

donde `A = 0.10` es la amplitud y `R_θ` es un residuo pequeño de una CNN (inicializado a cero, escalado a `0.005·tanh(...)`).

La decodificación con la clave `k` es un **filtro adaptado** (matched filter) sobre los tiles, seguido de una corrección de logits mediante una cabeza CNN condicionada por la clave:

```text
corr_k = < tiles(x), P[k] > / (A · N_tiles)        # ≈ ±1 en imagen limpia
logits_k = 4 · corr_k + H_φ(x, one_hot(key))
bits_k = (logits_k > 0)
```

Como los patrones de `key=1` son ortogonales a los de `key=0`, insertar `msg_2` no borra la correlación de `msg_1`. Además, el decodificador conoce la clave, por lo que puede leer cada slot por separado:

```text
img_1 = Enc(img_0, msg_1, key=0)
img_2 = Enc(img_1, msg_2, key=1)      → decode(img_2, key=0) = msg_1
img_3 = Enc(img_2, msg_3, key=2)      → decode(img_3, key=0) = msg_1
```

### 4.2 Componentes CNN compactos

- `KeyedEncoder`: CNN de 3 convoluciones (16 canales) que recibe `[imagen, portadora]` (6 canales) y produce un refinamiento residual acotado; su última capa se inicializa a cero.
- `KeyedDecoder`: cabeza CNN (32 canales, dos convoluciones stride 2, pooling global y capa lineal a 32 bits) condicionada por `one_hot(key)`; su última capa también se inicializa a cero, de modo que el filtro adaptado determinista domina desde el inicio.
- Capacidad: **32 bits por marca**; con 3 claves coexistentes se pueden recuperar hasta **96 bits** de la misma imagen.
- Los patrones se cachean por dispositivo (`_PATTERN_CACHE`) y no se guardan en el checkpoint (67 KB), por lo que el modelo es ligero y portable.

---

## 5. Entrenamiento

### 5.1 Flujo secuencial y función de pérdida

Por cada batch se muestrean `msg_1`, `msg_2` (y `msg_3` con probabilidad `seq3_prob = 0.2`):

```text
img_1  = Encoder(img_0, msg_1, key=0)
img_1' = light_attack(img_1)                 # opcional (prob. 0.6)
img_2  = Encoder(img_1', msg_2, key=1)
img_2' = final_attack(img_2)
```

Pérdida principal:

```text
L = w_img · ½[MSE(img_1, img_0) + MSE(img_2, img_0)]
    + BCE( decode(img_2', key=0), msg_1 )          # PRIORIDAD, peso 1.0
    + 0.35 · BCE( decode(img_2', key=1), msg_2 )   # trade-off / colisión
    + 0.35 · BCE( decode(img_1, key=0), msg_1 )    # ancla 1 ciclo
```

Si se activa el 3.er ciclo se añade `0.8·BCE(msg₁ desde img₃') + 0.25·BCE(msg₂) + 0.25·BCE(msg₃)` y el término de invisibilidad correspondiente.

### 5.2 Ataques durante el entrenamiento

- **Intermedio ligero** (entre `msg_1` y `msg_2`): identidad, ruido gaussiano suave, blur 3×3, resize 0,75–0,90 y JPEG diferenciable.
- **Final**: identidad, ruido gaussiano, blur, resize 0,5–0,8, crop+resize 0,85–0,95, JPEG diferenciable (`DiffJPEG` de `src/models/noise_layers.py`) y regeneración ligera (resize + blur + contraste + ruido).

### 5.3 Configuración e historial

| Parámetro | Valor |
|---|---|
| Dataset | 200 imágenes de `data/coco_subset/splits/train.txt` (el repo público incluye un subconjunto de 20 train / 5 val / 5 test; se amplía localmente) |
| Resolución | 256×256 |
| Epochs / steps | 6 epochs × 40 steps |
| Batch size | 4 |
| Optimizador | Adam, lr = 1e-3, grad clip = 2.0 |
| Pesos | `img_weight=3.0`, `msg2_weight=0.35`, `seq3_prob=0.2` |
| Dispositivo | MPS (Apple), fallback automático a CPU/CUDA |

| Epoch | Loss | PSNR (dB) | Acc(msg₁\|img₂) | Acc(msg₂\|img₂) |
|---:|---:|---:|---:|---:|
| 1 | 0.5410 | 30.28 | 0.930 | 0.941 |
| 2 | 0.4829 | 30.22 | 0.947 | 0.947 |
| 3 | 0.3644 | 29.81 | 0.981 | 0.987 |
| 4 | 0.3973 | 29.76 | 0.933 | 0.938 |
| 5 | 0.4345 | 29.32 | 0.949 | 0.964 |
| 6 | 0.4158 | 29.60 | 0.966 | 0.972 |

El accuracy de entrenamiento es menor que el de test limpio porque durante el entrenamiento se aplican ataques aleatorios en cada step.

---

## 6. Protocolo de evaluación

Evaluación sobre 5 imágenes del split de test de COCO (redimensionadas a 256×256), con 32 bits por marca y 3 mensajes aleatorios por imagen. Para cada método y cada ciclo (1, 2, 3) se aplican **13 escenarios**:

- `clean`
- JPEG: `jpeg_q75`, `jpeg_q50`, `jpeg_q30`
- Ruido gaussiano: `noise_s5`, `noise_s10`
- Crop+resize: `crop_keep90`, `crop_keep70`
- Escalado: `scale_050` (0,5× y vuelta a 256)
- Filtros/mejora: `blur_gauss`, `median_5`, `sharpen`
- Edición/regeneración ligera: `regen_light` (fallback sin GPU)

Métricas:

- **Invisibilidad**: PSNR (dB) y SSIM entre imagen original y atacada/marcada.
- **Robustez**: BER y Bit Accuracy de `msg_1`, `msg_2`, `msg_3` y de la última marca.
- **Coste**: tiempo medio de encode y decode por imagen (ms).
- **Capacidad**: bits por marca y bits coexistentes (96 bits con 3 claves).

Salidas: `results/eval_metrics.csv` (390 filas), `results/eval_summary.json`, `results/plots/*.png`.

---

## 7. Resultados

### 7.1 Secuencia limpia (1, 2 y 3 rondas)

| Método | Ciclos | PSNR (dB) | SSIM | Acc(msg₁) | BER(msg₁) | Acc(última) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline DWT-DCT-SVD | 1 | 36.65 | 0.979 | 1.000 | 0.000 | 1.000 |
| Baseline DWT-DCT-SVD | 2 | 41.04 | 0.990 | **0.519** | 0.481 | 1.000 |
| Baseline DWT-DCT-SVD | 3 | 36.62 | 0.979 | **0.481** | 0.519 | 1.000 |
| Neural keyed (ours) | 1 | 32.93 | 0.865 | 1.000 | 0.000 | 1.000 |
| Neural keyed (ours) | 2 | 29.92 | 0.783 | **1.000** | 0.000 | 1.000 |
| Neural keyed (ours) | 3 | 28.18 | 0.725 | **1.000** | 0.000 | 1.000 |

**Métrica estrella**: `Acc(msg_1 tras msg_2) = 1.000` para el modelo neuronal frente a `0.519` del baseline (≈ azar). El baseline conserva `msg_2` pero pierde `msg_1`.

![Secuencia de ciclos](results/plots/sequential_cycles.png)

### 7.2 Robustez tras 2 inserciones secuenciales + ataque

| Ataque | Acc(msg₁) baseline | Acc(msg₁) neural keyed | Acc(última) neural |
|---|---:|---:|---:|
| clean | 0.519 | **1.000** | 1.000 |
| jpeg_q75 | 0.519 | **1.000** | 1.000 |
| jpeg_q50 | 0.506 | **1.000** | 1.000 |
| jpeg_q30 | 0.550 | **1.000** | 0.981 |
| noise_s5 | 0.519 | **1.000** | 1.000 |
| noise_s10 | 0.519 | **1.000** | 1.000 |
| crop_keep90 | 0.494 | 0.500 | 0.544 |
| crop_keep70 | 0.475 | 0.500 | 0.594 |
| scale_050 | 0.519 | **1.000** | 1.000 |
| blur_gauss | 0.519 | **1.000** | 1.000 |
| median_5 | 0.525 | **0.912** | 0.900 |
| sharpen | 0.519 | **1.000** | 1.000 |
| regen_light | 0.531 | **1.000** | 1.000 |

![Robustez tras seq2](results/plots/robustness_after_seq2.png)

### 7.3 Invisibilidad vs robustez vs capacidad vs coste

| Método | PSNR seq2 (dB) | SSIM seq2 | Acc(msg₁) seq2 | Bits/marca | Bits coexistentes | Encode ms | Decode ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline DWT-DCT-SVD | 41.04 | 0.990 | 0.519 | 32 | 32 | 17.59 | 12.75 |
| Neural keyed | 29.92 | 0.783 | 1.000 | 32 | 96 (3 claves) | 41.93 | 9.79 |

El baseline gana en invisibilidad y velocidad de encode; el modelo propuesto gana en **recuperación secuencial** (`msg_1` tras `msg_2`/`msg_3`), **robustez** frente a ataques y **capacidad** (3 slots con clave). El decode del modelo propuesto es incluso más rápido que el del baseline en la medición realizada.

![Trade-off y coste](results/plots/tradeoff_cost.png)

---

## 8. Discusión y trade-offs

- **Invisibilidad**: el modelo neuronal usa una portadora de espectro ensanchado con amplitud 0,10, lo que baja el PSNR a ~30 dB tras 2 ciclos (frente a ~41 dB del baseline). Es un intercambio controlado: `amplitude` es un hiperparámetro directo para mover el trade-off (más amplitud → más robustez y menos PSNR). El refinamiento CNN está acotado a 0,005 para no degradar la imagen.
- **Robustez secuencial**: la clave ortogonal resuelve el problema de fondo del baseline; el filtro adaptado sobre 256 tiles da mucha redundancia y el decodificador CNN añade corrección. Los únicos fallos claros son crop+resize (rompe la rejilla de tiles de 16×16) y mediana 5×5 (elimina parte de la textura de alta frecuencia).
- **Capacidad**: el baseline solo puede recuperar la última marca; el modelo con 3 claves mantiene 32 bits por slot (96 bits coexistentes) con 67 KB de checkpoint.
- **Coste**: el encode neuronal es más lento por la generación/operaciones con los patrones y la CNN; el decode es muy rápido (~10 ms) porque el filtro adaptado es una correlación vectorizada. El patrón se genera una sola vez y se cachea por dispositivo.
- **Degradabilidad**: sin GPU funciona en CPU/MPS; `diffusers` es opcional; los scripts legacy de entrenamiento se adaptaron para no requerir `torchvision`.

---

## 9. Limitaciones y trabajo futuro

1. **Crop/resize**: mantener sincronización de tiles con rejilla o estimar desplazamiento/zoom permitiría recuperar marca bajo recorte.
2. **Filtro de mediana**: usar patrones de menor frecuencia o códigos de corrección (repetición/BCH) para subir la exactitud del 0,912 actual.
3. **Difusión real**: el ataque de regeneración con Stable Diffusion solo se ejecuta si hay `diffusers` y GPU; por defecto se usa el fallback ligero determinista (ya evaluado).
4. **Evaluación**: ampliar de 5 a 225 imágenes del test de COCO y reportar intervalos de confianza.
5. **Legacy**: los checkpoints `hidden_*` siguen disponibles para comparación histórica; el flujo principal es el modelo con claves.

---

## 10. Reproducibilidad

```bash
# Demo / smoke test (CSV + JSON + gráficos)
python scripts/demo.py
python scripts/demo.py --n_images 5 --source auto

# Evaluación completa
python scripts/evaluate.py --n_images 5

# Entrenamiento del modelo secuencial
python src/models/train_sequential.py \
  --epochs 6 --steps_per_epoch 40 --batch_size 4 --max_images 200 \
  --img_weight 3.0 --msg2_weight 0.35 --seq3_prob 0.2 \
  --output_name keyed_sequential_v1.pth

# Baseline clásico (semana 2)
python scripts/run_week2.py

# Legacy
python src/models/evaluate_model.py
python src/models/verify_v1.py
```

Archivos principales: `src/models/sequential_net.py`, `src/models/wrapper.py`, `src/models/train_sequential.py`, `src/models/noise_layers.py`, `src/attacks/pipeline.py`, `scripts/evaluate.py`, `scripts/demo.py`, `src/baselines/dwt_dct_svd.py`, `results/`.

---

## 11. División del proyecto para 5 personas

Cada persona debe dominar un bloque completo: saber **qué hace**, **por qué existe**, **qué números lo demuestran** y **qué archivo/comando lo reproduce**. La idea es que todos puedan responder preguntas básicas de cualquier parte, pero cada uno sea el experto de su bloque.

| Persona | Bloque | Archivos clave | Tiempo de exposición |
|---|---|---|---:|
| 1 | Problema, métricas y baseline clásico | `src/baselines/dwt_dct_svd.py`, `scripts/run_week2.py`, `results/eval_metrics.csv` | ~3 min |
| 2 | Arquitectura neuronal y wrapper | `src/models/sequential_net.py`, `src/models/wrapper.py`, `src/models/hidden_net.py` | ~3–4 min |
| 3 | Entrenamiento secuencial y pérdida | `src/models/train_sequential.py`, `src/models/noise_layers.py`, `checkpoints/keyed_sequential_v1_train_log.json` | ~3–4 min |
| 4 | Ataques y protocolo de evaluación | `src/attacks/pipeline.py`, `src/attacks/generative.py`, `scripts/evaluate.py` | ~3 min |
| 5 | Resultados, trade-offs, demo y conclusiones | `results/eval_summary.json`, `results/plots/`, `scripts/demo.py`, `README.md` | ~3–4 min |

### Persona 1 — Contexto, métricas y baseline DWT-DCT-SVD

**Qué debe aprender**
- Qué es un watermark invisible y qué significa el problema de **inserción secuencial** (`msg_1` → `msg_2` → `msg_3`).
- Métricas: **PSNR** (invisibilidad), **SSIM** (estructura), **BER** (tasa de error de bits) y **Bit Accuracy** (1 − BER).
- Cómo funciona el baseline DWT-DCT-SVD: transformada wavelet + DCT + SVD, payload de 32 bits, `insert`/`extract`; por qué `extract` devuelve la última marca y por qué falla con `msg_1` tras `msg_2`.
- Los números del baseline: PSNR 36,6–41,0 dB, Acc(msg₁) tras msg₂ = 0,519.

**Archivos y comandos**
- `src/baselines/dwt_dct_svd.py`, `scripts/run_week2.py`, `results/eval_metrics.csv`, fila baseline.
- Comando: `python scripts/run_week2.py` / `python scripts/demo.py --n_images 5` (mirar filas baseline).

**Puntos que debe exponer**
1. Motivación y requisito estrella.
2. Definición de PSNR/SSIM/BER/Acc.
3. Diseño del baseline y su límite estructural (no tiene claves/slots).
4. Evidencia: tabla secuencial del baseline (1, 2, 3 ciclos) y por qué 0,52 ≈ azar.

**Preguntas típicas**
- ¿Por qué el baseline mantiene `msg_2` pero no `msg_1`? → porque el extractor solo modela una marca y la última sobrescribe a la anterior.
- ¿Qué significa BER 0,481? → casi la mitad de los bits difieren = aleatorio.
- ¿Por qué usar DWT-DCT-SVD y no LSB? → es un baseline robusto estándar de la literatura; LSB es muy frágil a compresión/ruido.

### Persona 2 — Arquitectura neuronal: Encoder, Decoder y wrapper

**Qué debe aprender**
- Por qué la solución es **subespacio/clave + CNN compacta**.
- Cómo se construyen los patrones: tile 16×16, media cero por canal, norma unitaria, banco determinista por clave (`seed=2024`), cacheado por dispositivo.
- Fórmula de inserción: `x + A·Σ(2m−1)·P + refinamiento CNN`; `A=0.10`, refinamiento `0.005·tanh`.
- Fórmula de decodificación: filtro adaptado con la misma clave + cabeza CNN condicionada por `one_hot(key)`; logits = `4·corr + H(x,key)`.
- Por qué la ortogonalidad entre claves permite leer `msg_1` tras `msg_2`; capacidad: 32 bits/marca, 3 claves = 96 bits.
- Diferencia entre `KeyedWatermarker` (nuevo) y `NeuralWatermarker` legacy; API `encode(img,msg,key)` / `decode(img,key)`.

**Archivos y comandos**
- `src/models/sequential_net.py`, `src/models/wrapper.py`, `src/models/hidden_net.py` (legacy).
- Comando: `python -c` corto o `scripts/demo.py` para ver `Acc(msg_1 after msg_2)=1.000`.

**Puntos que debe exponer**
1. Diagrama del flujo `img_0 → Enc(key0,msg1) → img_1 → Enc(key1,msg2) → img_2`.
2. Por qué los patrones tienen media cero y norma unitaria.
3. Papel real de la CNN (refinamiento acotado y cabeza condicionada) y por qué se inicializa a cero.
4. Wrapper: formatos soportados (PIL/NumPy/Tensor), selección de checkpoint y degradación CPU/GPU.

**Preguntas típicas**
- ¿Qué pasa si uso la clave equivocada para decodificar? → la correlación con patrones de otra clave es ~0 y la salida es aleatoria (~0,5).
- ¿Por qué no se guardan los patrones en el checkpoint? → se regeneran determinísticamente con la semilla; el checkpoint pesa solo 67 KB.
- ¿La CNN es imprescindible? → no; el filtro adaptado ya funciona, la CNN refina y permite entrenar el objetivo secuencial.

### Persona 3 — Entrenamiento secuencial y pérdida

**Qué debe aprender**
- El objetivo de entrenamiento paso a paso: `img_1 = Enc(msg1)` → `light_attack` → `img_2 = Enc(msg2)` → `final_attack` → decodificar `msg_1` con `key=0` (prioritario) y `msg_2` con `key=1` (trade-off).
- Fórmula de la pérdida: MSE ponderado + BCE(msg₁) peso 1,0 + 0,35·BCE(msg₂) + 0,35·BCE ancla; 3.er ciclo opcional con `seq3_prob=0.2`.
- Ataques diferenciables: ruido, blur, resize/crop, `DiffJPEG`, regeneración ligera.
- Dataset con fallback: COCO split → `data/samples/` → sintético procedural; sin `torchvision`.
- Hiperparámetros: 200 imágenes, 6 epochs × 40 steps, batch 4, Adam lr 1e-3, `img_weight=3.0`, `msg2_weight=0.35`; dispositivo `cuda > mps > cpu`.
- Evolución del entrenamiento (loss, PSNR, Acc1/Acc2) y por qué el accuracy de train es menor que el de test (ataques aleatorios).

**Archivos y comandos**
- `src/models/train_sequential.py`, `src/models/noise_layers.py`, `checkpoints/keyed_sequential_v1.pth`, `checkpoints/keyed_sequential_v1_train_log.json`.
- Comando de entrenamiento (ver README) y `cat keyed_sequential_v1_train_log.json`.

**Puntos que debe exponer**
1. Diagrama de la secuencia y de la pérdida.
2. Por qué `msg_1` tiene peso 1,0 y `msg_2` 0,35: prioridad vs trade-off/colisión.
3. Por qué el refinamiento CNN se limita a 0,005 (evitar caída de PSNR).
4. Fallback de dataset y dispositivo; tabla resumen de epochs.

**Preguntas típicas**
- ¿Por qué no entrenar solo con `msg_2` como antes? → porque el modelo aprende a sobrescribir; con la pérdida prioritaria de `msg_1` aprende a preservarlo.
- ¿Qué pasa si no hay GPU? → el script elige MPS/CPU; es más lento pero funciona; el demo no necesita GPU.
- ¿Por qué el 3.er ciclo se muestrea con probabilidad 0,2? → para cubrir 1/2/3 rondas sin triplicar coste, priorizando el caso estrella de 2 rondas.

### Persona 4 — Ataques y evaluación

**Qué debe aprender**
- Diferencia entre ataque intermedio ligero (train) y ataque final (train/eval).
- Los 13 escenarios de evaluación y cómo se implementan en `src/attacks/pipeline.py`: JPEG 444 con calidades 75/50/30, ruido gaussiano, crop+resize, scale 0.5, blur, mediana, sharpen, regeneración ligera.
- Cómo funciona el fallback de regeneración (downsample/upsample + blur + contraste + ruido) y cuándo se usaría difusión real (`diffusers` + GPU, `src/attacks/generative.py`).
- Protocolo: 5 imágenes test COCO, 256×256, 32 bits, 3 mensajes por imagen, 390 filas CSV = 2 métodos × 5 imágenes × 3 ciclos × 13 escenarios.
- Esquema CSV/JSON y métricas agregadas; cómo se calcula `Acc(msg_1)` para baseline (decodifica la última y se compara con msg1) y para neural (decode con key=0).
- Coste y capacidad medidos.

**Archivos y comandos**
- `src/attacks/pipeline.py`, `src/attacks/generative.py`, `scripts/evaluate.py`, `results/eval_metrics.csv`, `results/eval_summary.json`.
- Comando: `python scripts/evaluate.py --n_images 5`; inspeccionar CSV/JSON.

**Puntos que debe exponer**
1. Lista de ataques y por qué cada uno importa (JPEG/ruido/crop/filtros/regeneración).
2. Cómo se aplica la secuencia y qué se compara en cada fila.
3. Resultados de robustez: dónde gana el modelo y dónde falla (crop, mediana).
4. Trazabilidad: CSV/JSON/reproducibilidad y fallback sin GPU.

**Preguntas típicas**
- ¿Por qué crop+resize falla? → rompe la rejilla de tiles de 16×16; el filtro adaptado pierde alineación.
- ¿Por qué mediana 5×5 baja a 0,912? → suaviza el patrón de alta frecuencia.
- ¿Por qué JPEG 4:4:4? → para aislar el efecto de cuantización sin submuestreo de croma, consistente con la evaluación previa del equipo.

### Persona 5 — Resultados, trade-offs, demo y conclusiones

**Qué debe aprender**
- Leer e interpretar `results/eval_summary.json` y las 3 figuras de `results/plots/`.
- Tabla secuencial completa (PSNR/SSIM/Acc/BER en 1, 2, 3 ciclos) y métrica estrella `Acc(msg_1 tras msg_2)=1.000` vs baseline 0.519.
- Trade-offs: invisibilidad (PSNR/SSIM) vs robustez (Acc) vs capacidad (32/96 bits) vs coste (encode/decode ms).
- Limitaciones y trabajo futuro; comparación justa con baseline.
- Ejecutar la demo en vivo (`python scripts/demo.py`) y explicar las salidas.

**Archivos y comandos**
- `results/eval_summary.json`, `results/plots/*.png`, `scripts/demo.py`, `README.md`, `REPORT_FINAL.md`.
- Comando: `python scripts/demo.py` y `python scripts/demo.py --n_images 5 --source auto`.

**Puntos que debe exponer**
1. Resumen de resultados y figura de secuencia (destacar `msg_1` tras `msg_2`).
2. Figura de robustez y explicación de fallos (crop/mediana).
3. Figura de trade-off/coste + tabla de capacidad.
4. Limitaciones, mejoras propuestas y cierre; demo en vivo si el tiempo lo permite.

**Preguntas típicas**
- ¿Por qué el modelo neuronal tiene peor PSNR? → portadora de espectro ensanchado con amplitud 0,10; es el coste de la robustez secuencial, ajustable con `amplitude`.
- ¿Qué mejoraría primero? → sincronización para crop y códigos de corrección para mediana; ampliar evaluación a todo el test.
- ¿Qué conclusión principal? → el baseline no puede preservar `msg_1` por diseño; la clave/subespacio + CNN lo consigue con exactitud 1,0 a 1/2/3 ciclos con un modelo de 67 KB.

---

## 12. Guion sugerido de presentación (15–18 min)

| Min | Persona | Contenido |
|---:|---|---|
| 0–3 | 1 | Problema, requisito estrella, métricas, baseline y su fallo secuencial |
| 3–6 | 2 | Arquitectura: claves ortogonales, formulas, CNN, wrapper |
| 6–10 | 3 | Entrenamiento secuencial, pérdida, ataques en train, hiperparámetros |
| 10–13 | 4 | Ataques en eval, protocolo, CSV/JSON, robustez y fallos |
| 13–17 | 5 | Resultados, trade-offs, demo (`python scripts/demo.py`), limitaciones y cierre |

**Consejo de estudio para el grupo**
1. Cada persona prepara su bloque con el informe y abre su(s) archivo(s) para localizar las funciones exactas.
2. Ensayo conjunto: cada uno explica 3–4 min y los demás hacen una pregunta de su bloque.
3. Todos deben saber responder de memoria: **qué es `msg_1`, `msg_2`, por qué falla el baseline, y por qué el modelo con claves lo resuelve**.

---

## Anexo: estructura relevante del repositorio

```text
src/baselines/dwt_dct_svd.py          # baseline clásico
src/models/hidden_net.py              # CNN legacy
src/models/sequential_net.py          # modelo keyed (Encoder/Decoder + patrones)
src/models/wrapper.py                 # wrappers NeuralWatermarker / KeyedWatermarker
src/models/train_sequential.py        # entrenamiento secuencial (requisito estrella)
src/models/noise_layers.py            # ataques diferenciables (DiffJPEG, ruido, blur)
src/attacks/pipeline.py               # ataques de evaluación RGB + regeneración fallback
src/attacks/generative.py             # difusión opcional (degradable)
src/eval/                             # métricas y scripts legacy
scripts/evaluate.py / scripts/demo.py # evaluación, CSV/JSON, gráficos, demo
scripts/run_week2.py                  # evaluación semana 2 del baseline
checkpoints/keyed_sequential_v1.pth   # checkpoint final (67 KB)
results/eval_metrics.csv              # 390 filas de evaluación
results/eval_summary.json             # métricas agregadas
results/plots/                        # 3 figuras PNG
results/legacy/                       # resultados históricos (semana 2, modelo legacy)
data/coco_subset/                     # 30 imágenes COCO (20/5/5) + splits
data/samples/                         # 5 imágenes de ejemplo + ataques de difusión
docs/                                 # informes semanales PDF + generador del informe final
REPORT_FINAL.md / REPORT_FINAL.pdf    # informe final
```
