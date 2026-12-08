# Laudo Técnico de Acurácia e Desempenho Computacional (T13 — B5 -> SIS-1)

- **Artefato:** `app-sports` (v`1.1.0`)
- **Dataset Version:** `1.0.0` (Partição avaliada: `test`, estritamente disjunta do treino)
- **Hardware de Aferição (Degrau A):** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (Resolução `640x640`)
- **Data de Geração:** `2026-11-06T00:41:27Z`

---

## 1. Comparativo de Qualidade de Detecção (Acurácia)

| Precisão | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Variação mAP@0.5 (vs FP32) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | 0.9750 | 0.6068 | 1.0000 | 0.9587 | 0.0000 |
| **FP16 (Half)** | 0.9748 | 0.5823 | 1.0000 | 0.9585 | -0.0002 |
| **INT8 (Quantizado)** | 0.9751 | 0.6098 | 0.9768 | 0.9630 | +0.0001 |

---

## 2. Comparativo de Desempenho Computacional (Latência, FPS, Memória e Tamanho)

| Precisão | Footprint Pesos | Latência Média (1 quadro) | Latência P95 | Throughput (FPS) | Pico VRAM Alocada | Speedup (vs FP32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | 36.17 MB | 13.36 ms | 13.91 ms | 74.8 FPS | 122.9 MB | 1.00x |
| **FP16 (Half)** | 18.09 MB | 8.22 ms | 8.41 ms | 121.6 FPS | 113.2 MB | 1.63x |
| **INT8 (ONNX CPU)** | 9.41 MB | 138.86 ms | 166.21 ms | 7.2 FPS | 0.0 MB | 0.10x |

> **Detalhamento do Pipeline Interno (em lote / batch=8):**
> - **FP32:** Pré-proc `0.47 ms` | Inferência `8.01 ms` | Pós-proc `0.37 ms`
> - **FP16:** Pré-proc `0.47 ms` | Inferência `6.59 ms` | Pós-proc `0.47 ms`

---

## 3. Parecer Técnico para Compilação TensorRT em P2 (Squad SIS-1)
Compilar engine TensorRT em FP16 na Jetson Orin Nano (P2): reduz o footprint dos pesos pela metade (36.17 MB -> 18.09 MB), atinge 121.6 FPS (latência média de 8.22 ms/quadro, speedup de 1.63x sobre FP32) e mantém variação de mAP@0.5 desprezível (-0.0002).
