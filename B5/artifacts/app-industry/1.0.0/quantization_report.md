# Laudo Técnico de Acurácia e Desempenho Computacional (T13 — B5 -> SIS-1)

- **Artefato:** `app-industry` (v`1.0.0`)
- **Dataset Version:** `1.0.0` (Partição avaliada: `test`, estritamente disjunta do treino)
- **Hardware de Aferição (Degrau A):** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (Resolução `640x640`)
- **Data de Geração:** `2026-11-06T00:40:22Z`

---

## 1. Comparativo de Qualidade de Detecção (Acurácia)

| Precisão | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Variação mAP@0.5 (vs FP32) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | 0.9950 | 0.9144 | 0.9986 | 1.0000 | 0.0000 |
| **FP16 (Half)** | 0.9950 | 0.9144 | 0.9986 | 1.0000 | +0.0000 |
| **INT8 (Quantizado)** | 0.9950 | 0.9056 | 0.9981 | 1.0000 | +0.0000 |

---

## 2. Comparativo de Desempenho Computacional (Latência, FPS, Memória e Tamanho)

| Precisão | Footprint Pesos | Latência Média (1 quadro) | Latência P95 | Throughput (FPS) | Pico VRAM Alocada | Speedup (vs FP32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | 42.67 MB | 14.10 ms | 14.65 ms | 70.9 FPS | 122.0 MB | 1.00x |
| **FP16 (Half)** | 21.34 MB | 8.74 ms | 9.11 ms | 114.4 FPS | 134.7 MB | 1.61x |
| **INT8 (ONNX CPU)** | 10.96 MB | 104.53 ms | 136.74 ms | 9.6 FPS | 0.0 MB | 0.13x |

> **Detalhamento do Pipeline Interno (em lote / batch=8):**
> - **FP32:** Pré-proc `1.12 ms` | Inferência `11.81 ms` | Pós-proc `0.92 ms`
> - **FP16:** Pré-proc `1.02 ms` | Inferência `6.85 ms` | Pós-proc `1.0 ms`

---

## 3. Parecer Técnico para Compilação TensorRT em P2 (Squad SIS-1)
Compilar engine TensorRT em FP16 na Jetson Orin Nano (P2): reduz o footprint dos pesos pela metade (42.67 MB -> 21.34 MB), atinge 114.4 FPS (latência média de 8.74 ms/quadro, speedup de 1.61x sobre FP32) e mantém variação de mAP@0.5 desprezível (+0.0000).
