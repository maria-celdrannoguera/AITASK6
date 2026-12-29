# 6_AI — Robust Deep Learning Watermarking System Resistant to Sequential Watermark Embedding

Sistema de watermarking invisible con **recuperación de `msg_1` tras re-inserciones secuenciales** (`msg_2`, opcional `msg_3`) en la misma imagen. Incluye baseline clásico, modelo CNN compacto con subespacios ortogonales por clave, ataques de evaluación, entrenamiento degradable (GPU/MPS/CPU) y una demo en un solo comando.

## Comando único (demo / smoke test)

```bash
python scripts/demo.py
# o sobre las 5 imágenes de ejemplo:
python scripts/demo.py --n_images 5 --source samples
```

Genera:
- `results/eval_metrics.csv` (métricas por método/imagen/ciclos/ataque)
- `results/eval_summary.json` (agregados, capacidad, coste, métrica estrella)
- `results/plots/sequential_cycles.png`
- `results/plots/robustness_after_seq2.png`
- `results/plots/tradeoff_cost.png`

## Estructura del repositorio

```text
src/
  models/      # red neuronal, wrapper, entrenamiento, capas de ataque diferenciables
  baselines/   # baseline clásico DWT-DCT-SVD
  attacks/     # ataques de evaluación y regeneración (fallback / difusión opcional)
  eval/        # métricas y scripts legacy
scripts/       # demo.py, evaluate.py, run_week2.py
checkpoints/   # pesos entrenados (keyed_sequential_v1.pth = modelo final)
results/       # eval_metrics.csv, eval_summary.json, plots/, legacy/
data/          # coco_subset (20 train / 5 val / 5 test), samples (5 imágenes + ataques)
docs/          # informes semanales PDF, generador del informe final
REPORT_FINAL.md / REPORT_FINAL.pdf   # informe final y división del equipo (5 personas)
README.md / requirements.txt
```

Informe completo: **`REPORT_FINAL.pdf`** (regenerable con `python docs/make_report_pdf.py`). Incluye resultados, figuras y la división del trabajo en 5 bloques.

## 1. Qué se ha mantenido del trabajo previo

- `src/baselines/dwt_dct_svd.py` + `scripts/run_week2.py`: baseline clásico DWT-DCT-SVD y evaluación semana 2 (intactos).
- `src/models/hidden_net.py` + checkpoints `hidden_clean_v1.pth`, `hidden_robust_v2.pth`, `hidden_sequential_v3.pth`: modelo secuencial legacy (intacto, se puede seguir evaluando con `src/models/evaluate_model.py`).
- `data/samples/diffusion_attacks/` y `src/attacks/generative.py`: datos/script de ataque generativo con difusión (ahora protegido con `main()` y fallback si no hay `diffusers`/GPU).
- `src/eval/metrics.py`: métricas auxiliares.

**Problema detectado en el modelo legacy:** tras insertar `msg_2`, el decoder devolvía ~0.66 de exactitud de bits para `msg_1` (y ~0.47 tras 3 rondas), porque el entrenamiento solo optimizaba el último mensaje y el segundo watermark tapaba al primero.

**Solución pragmática añadida (requisito estrella):** subespacios ortogonales por clave + CNN compacta.

## 2. Arquitectura del modelo secuencial (`src/models/sequential_net.py`)

- Mensaje: **32 bits** por marca (igual que el baseline).
- **Claves/slots `0, 1, 2`** (hasta 3 marcas coexistentes = 96 bits).
- Para cada clave se genera un banco determinista de patrones pseudoaleatorios por tile 16×16, de media cero por canal y norma unitaria.
- `KeyedEncoder`: portadora de espectro ensanchado `amplitude * Σ signed(msg_m) * pattern[key, tile, m]` + CNN refinadora compacta (residuo inicializado a cero) con `amplitude=0.10`.
- `KeyedDecoder`: filtro adaptado (matched filter) con los patrones de la clave + cabeza CNN condicionada por clave (corrección de logits inicializada a cero).
- Al ser patrones de claves distintas (aprox.) ortogonales, insertar `msg_2` con `key=1` no borra `msg_1` con `key=0`:
  `img_1 = Enc(img_0, msg_1, key=0)` → `img_2 = Enc(img_1, msg_2, key=1)` → `decode(img_2, key=0) ≈ msg_1`.
- Es la solución sencilla de "subespacio/clave + cabezal auxiliar" permitida por el enunciado; la CNN añade refinamiento y permite entrenar con el objetivo secuencial.

## 3. Entrenamiento (`src/models/train_sequential.py`)

Objetivo estrella implementado:

```text
img_1 = Encoder(img_0, msg_1, key=0)
img_1' = light_attack(img_1)              # ataque intermedio ligero (opcional)
img_2 = Encoder(img_1', msg_2, key=1)
img_2' = final_attack(img_2)              # JPEG / ruido / crop / resize / blur / regen
logits_msg1 = decode_logits(img_2', key=0)   # PRIORIDAD (peso 1.0)
logits_msg2 = decode_logits(img_2', key=1)   # trade-off (peso 0.35)
loss = w_img * MSE(img_1,img_0)/(...) + BCE(msg1) + w_msg2 * BCE(msg2) + 0.35 * BCE(msg1 desde img_1)
```

- Con probabilidad `--seq3_prob` se añade un 3.er ciclo (`key=2`) manteniendo `msg_1` como pérdida prioritaria.
- Ataques diferenciables en train: ruido gaussiano, blur, resize/crop, JPEG diferenciable (`src/models/noise_layers.py`) y regeneración ligera (blur+resize+contraste+ruido).
- Dataset: `data/coco_subset/splits/train.txt` si existe; si no, imágenes locales de `data/samples/`; si no hay ninguna, **fallback sintético procedural**. No requiere `torchvision` ni `diffusers`.
- Dispositivo automático `cuda > mps > cpu`.

```bash
python src/models/train_sequential.py \
  --epochs 6 --steps_per_epoch 40 --batch_size 4 --max_images 200 \
  --img_weight 3.0 --msg2_weight 0.35 --seq3_prob 0.2 \
  --output_name keyed_sequential_v1.pth
```

Checkpoint: `checkpoints/keyed_sequential_v1.pth` + log `..._train_log.json`.
El ciclo 1 se cubre con la pérdida ancla (`msg1` desde `img_1`), el ciclo 2 es el objetivo principal y el 3.er ciclo se muestrea con `--seq3_prob`.

## 4. Ataques y evaluación (`src/attacks/pipeline.py`, `scripts/evaluate.py`)

Ataques en eval (RGB uint8 256×256):
- Secuenciales: 1, 2 y 3 rondas de inserción.
- JPEG q75/q50/q30.
- Ruido gaussiano σ=5/10.
- Crop+resize (keep 0.90/0.70) y scale 0.5.
- Filtrado/mejora: blur gaussiano, mediana 5×5, sharpen.
- Edición/regeneración ligera: `regen_light` (fallback determinista sin GPU: downsample/upsample + blur + contraste + ruido). Si `diffusers` y GPU están disponibles, `src/attacks/generative.py` puede usar Stable Diffusion img2img; si falta, usa el fallback sin bloquear.

Evaluación:

```bash
python scripts/evaluate.py --n_images 5
```

Métricas: PSNR, SSIM, BER y Bit Accuracy de `msg_1`, `msg_2`, `msg_3` y del último mensaje, por método/ciclos/ataque, más coste medio encode/decode (ms) y capacidad.

## 5. Resultados de la ejecución de referencia

`python scripts/demo.py --n_images 5 --source auto` (5 imágenes del split de test COCO, 13 escenarios de ataque, 1/2/3 ciclos; media de 5 imágenes):

| Método | Ciclos | PSNR (dB) | SSIM | Acc(msg₁) | BER(msg₁) | Acc(última) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline DWT-DCT-SVD | 1 | 36.65 | 0.979 | 1.000 | 0.000 | 1.000 |
| Baseline DWT-DCT-SVD | 2 | 41.04 | 0.990 | **0.519** | 0.481 | 1.000 |
| Baseline DWT-DCT-SVD | 3 | 36.62 | 0.979 | **0.481** | 0.519 | 1.000 |
| Neural keyed (ours) | 1 | 32.93 | 0.865 | 1.000 | 0.000 | 1.000 |
| Neural keyed (ours) | 2 | 29.92 | 0.783 | **1.000** | 0.000 | 1.000 |
| Neural keyed (ours) | 3 | 28.18 | 0.725 | **1.000** | 0.000 | 1.000 |

Métrica estrella: **Acc(msg₁) tras msg₂ = 1.000** (baseline 0.519 ≈ azar). El baseline mantiene `msg₂` (1.000) pero pierde `msg₁` porque `extract` devuelve la última marca insertada.

Robustez tras 2 inserciones secuenciales + ataque (Acc(msg₁), media 5 imágenes):

| Ataque | Baseline | Neural keyed |
|---|---:|---:|
| clean | 0.519 | **1.000** |
| JPEG q75 / q50 / q30 | 0.519 / 0.506 / 0.550 | **1.000 / 1.000 / 1.000** |
| Ruido σ=5 / σ=10 | 0.519 / 0.519 | **1.000 / 1.000** |
| Scale 0.5 | 0.519 | **1.000** |
| Blur gaussiano | 0.519 | **1.000** |
| Sharpen | 0.519 | **1.000** |
| Median 5×5 | 0.525 | **0.912** |
| Regeneración ligera (fallback) | 0.531 | **1.000** |
| Crop keep 0.90 / 0.70 | 0.494 / 0.475 | 0.500 / 0.500 |

Coste medio medido en `results/eval_summary.json` (encode/decode por imagen): baseline ~17.6/12.8 ms; neural keyed ~41.9/9.8 ms en esta máquina (CPU).

## 6. Baseline clásico y scripts previos

```bash
python scripts/run_week2.py                 # baseline DWT-DCT-SVD, 5 imágenes test, 15 ataques (CSV en results/legacy/)
python src/models/evaluate_model.py     # evaluación del modelo legacy v3
python src/models/verify_v1.py          # verificación visual del modelo legacy v1
python src/attacks/generative.py        # opcional: regenerar ataques de difusión (requiere diffusers + GPU)
```

## 7. Trade-offs (invisibilidad vs robustez vs capacidad vs coste)

- **Invisibilidad**: el baseline DWT-DCT-SVD es más invisible (PSNR ~37–41 dB), el modelo secuencial queda en ~29–34 dB según ciclos (trade-off por usar portadora de espectro ensanchado). Ajustar `amplitude` en `KeyedWatermarkerNet` mueve este trade-off (0.10 por defecto).
- **Robustez secuencial**: el baseline **no** conserva `msg_1` tras `msg_2` (exactitud ~0.47–0.50 ≈ azar, porque `extract` devuelve la última marca); el modelo con claves recupera `msg_1` con exactitud ~1.0 tras 2 y 3 ciclos limpios y mantiene alta exactitud bajo JPEG/ruido/scale/blur/sharpen/regen.
- **Capacidad**: 32 bits por marca; el baseline solo mantiene 1 marca legible (32 bits), el modelo secuencial mantiene hasta 3 claves legibles (96 bits coexistentes).
- **Coste**: baseline muy rápido (~decenas de ms); el modelo CNN por lotes pequeños en CPU/MPS añade decenas de ms por encode/decode (ver `tradeoff_cost.png`). El patrón de portadora se cachea por dispositivo.
- **Limitaciones**: crop agresivo con reescalado desalinea los tiles (cae la exactitud), mediana 5×5 destruye parte del patrón de alta frecuencia, y la regeneración con difusión real solo se ejecuta si hay `diffusers`+GPU; por defecto se usa el fallback ligero. El modelo secuencial está entrenado a 256×256 y la demo/evaluación usan ese tamaño.
