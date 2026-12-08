# Laudo Técnico de Acurácia e Desempenho Computacional (T13 — B5 -> SIS-1)

- **Artefato:** `app-sports` (v`1.2.0`)
- **Dataset Version:** `1.0.0` (Partição avaliada: `test`, estritamente disjunta do treino)
- **Hardware de Aferição (Degrau A):** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (Resolução `1280x1280`)
- **Data de Geração:** `2026-11-06T01:45:07Z`

---

## 1. Comparativo de Qualidade de Detecção (Acurácia)

| Precisão | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Variação mAP@0.5 (vs FP32) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | 0.9653 | 0.5762 | 0.9835 | 0.8782 | 0.0000 |
| **FP16 (Half)** | 0.9582 | 0.5637 | 0.9768 | 0.8824 | -0.0071 |
| **INT8 (Quantizado)** | 0.9615 | 0.5639 | 0.9530 | 0.8941 | -0.0038 |

---

## 2. Comparativo de Desempenho Computacional (Latência, FPS, Memória e Tamanho)

| Precisão | Footprint Pesos | Latência Média (1 quadro) | Latência P95 | Throughput (FPS) | Pico VRAM Alocada | Speedup (vs FP32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Baseline)** | 12.18 MB | 24.21 ms | 26.74 ms | 41.3 FPS | 104.5 MB | 1.00x |
| **FP16 (Half)** | 6.09 MB | 16.31 ms | 18.73 ms | 61.3 FPS | 71.4 MB | 1.48x |
| **INT8 (ONNX CPU)** | 3.68 MB | 257.31 ms | 310.60 ms | 3.9 FPS | 0.0 MB | 0.09x |

> **Detalhamento do Pipeline Interno (em lote / batch=8):**
> - **FP32:** Pré-proc `1.91 ms` | Inferência `12.59 ms` | Pós-proc `0.49 ms`
> - **FP16:** Pré-proc `2.36 ms` | Inferência `8.15 ms` | Pós-proc `1.44 ms`

---

## 3. Parecer Técnico para Compilação TensorRT em P2 (Squad SIS-1)
Compilar engine TensorRT em FP16 na Jetson Orin Nano (P2): reduz o footprint dos pesos pela metade (12.18 MB -> 6.09 MB), atinge 61.3 FPS (latência média de 16.31 ms/quadro, speedup de 1.48x sobre FP32) e mantém variação de mAP@0.5 desprezível (-0.0071).
