# Análise de Inferência na Jetson Orin Nano — Artefatos B5 (MOD-1)

**Disciplina:** ODS 2026/2 (UFSJ) — Squad MOD-1 (`B5` + `I1`)
**Hardware alvo:** NVIDIA Jetson Orin Nano 8GB (JetPack r36.4.0 · TensorRT `FP16` via runtime `P2`)
**Hardware de referência B5 (Desenvolvimento):** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`quantization_report.json`)

Este documento consolida as métricas de avaliação e quantização geradas no `B5` com o **benchmark padronizado de produção (`150` quadros por modelo, `0` lacunas de sequência)** coletado diretamente na **Jetson Orin Nano** via `demo_kafka_bus.py --role benchmark` sobre o broker Kafka (`34.66.235.91:9093`).

---

## 1. Benchmark Padronizado na Jetson (`P2 / TensorRT FP16`, 150 frames por modelo)

| Aplicação / Squad | Engine na Jetson | Entrada | FPS B5 (`RTX 3050 FP16`) | FPS Publicado (Jetson) | FPS Regime Perm. | FPS Consumidor Kafka | Latência E2E Média / p50 / p95 / Máx | Detecções em 150 frames |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Placas (`A8` / `VER5`)** | `app-plates-1.0.0-fp16` | `640×640` | `108.9 FPS` (`9.18 ms`) | **58.48 FPS** | **58.59 FPS** | `53.80 FPS` | **`62.88 ms`** / `60.00 ms` / `99.00 ms` / `109.00 ms` | `150` em `150/150` frames |
| **EPI (`A5` / `VER3`, `A3` / `VER6`)** | `app-epi-1.0.0-fp16` | `640×640` | `118.3 FPS` (`8.45 ms`) | **54.84 FPS** | **55.89 FPS** | `54.12 FPS` | **`65.35 ms`** / `58.00 ms` / `105.00 ms` / `231.00 ms` | `452` em `150/150` frames |
| **Esporte (`A4` / `INV1`)** | `app-sports-1.2.0-fp16` | `1280×1280` | `61.3 FPS` (`16.31 ms`) | **40.00 FPS** | **40.24 FPS** | `39.16 FPS` | **`94.13 ms`** / `87.00 ms` / `145.00 ms` / `148.00 ms` | `1` em `1/150` frames |
| **Indústria (`A1` / `VER1`)** | `app-industry-1.1.0-fp16` | `640×640` | *(substituiu `1.0.0`)* | **36.34 FPS** | **36.25 FPS** | `37.39 FPS` | **`22.75 ms`** / `19.00 ms` / `27.00 ms` / `197.00 ms` | **`593`** em `150/150` frames |

> **Integridade de entrega:** todos os **4 modelos** fecharam `150/150` quadros recebidos com **0 lacunas de `sequence`** (`sequence_gaps = 0`), executando em GPU TensorRT `FP16` sob demanda pelo orquestrador FIFO do `I1`.

---

## 2. Análise Detalhada por Frente e Achados de Engenharia

### 2.1. Por que `FP16` no TensorRT (`P2`)
Os relatórios `quantization_report.json` de `B5` já demonstravam em GPU NVIDIA que `FP32 -> FP16` reduz o tamanho dos pesos em **~50%** (`21.34 MB` vs. `42.68 MB` nos modelos `640×640`; `6.09 MB` vs. `12.18 MB` no `app-sports:1.2.0`), mantém variação de `mAP@0.5` abaixo de `0.008` (`-0.0005` em EPI, `0.0` em placas, `-0.0071` em esporte) e entrega speedup de **1.48× a 1.64×**. Em todas as 4 aplicações na Jetson Orin Nano, os engines `FP16` rodaram acima de **36 FPS** ponta a ponta com latência mediana (`p50`) entre **19 ms e 87 ms**.

### 2.2. `app-sports:1.2.0-fp16` (`1280×1280` — `INV1/A4`): Salto de ~20 FPS para 40.00 FPS
- **Antes do paralelismo:** rodando em `1280×1280`, a entrega inicial relatada pelo `A4` ficava em ~20 FPS (e o aceite de 02/12 levou ~21 s para uma sessão de 150 frames), obrigando a equipe a desacelerar o vídeo local.
- **Após `PrefetchedFrameIterator` (CPU\|\|GPU) + letterbox C++/NEON:** dobrou para **`40.00 FPS`** (`40.24 FPS` em regime permanente), superando vídeos padrão de 30 FPS com folga.
- **Leitura da latência (`94.13 ms` média vs. `25 ms/quadro`):** com `prefetch_buffer=2`, 2–3 quadros ficam em pipeline entre `captured_at` (decodificação CPU) e `published_at` (GPU + Kafka), mantendo vazão contínua de 40 FPS e p95 abaixo de 150 ms (`145.00 ms`).

### 2.3. `app-epi:1.0.0-fp16` (`640×640` — `VER3/A5` & `VER6/A3`)
- **Benchmark padronizado (08/12):** **`54.84 FPS`** (`55.89 FPS` em regime permanente), **`452` detecções** (`~3,01` objetos/quadro) em `150/150` quadros, latência E2E `p50 = 58.00 ms` (`p95 = 105.00 ms`).
- **Breakdown medido no log do `I1` (04/12, `VER3_epi_64s.mp4`, `1920×1080`, `600` frames):** `78.3 FPS` (`7.66 s`), com `decode=7.1 ms`, `pre=4.6 ms`, **`infer=9.2 ms`** e `pub=1.2 ms`.
- **Ajuste operacional decorrente:** como o modelo rodava bem acima dos `24 FPS` do vídeo do `A5`, foi corrigido o pacing de `realtime_sync` em `I1/detector/ingestion.py` para manter o vídeo em cadência real (~25 s para 600 quadros) e viabilizar a regra temporal de `> 10 s` sem capacete.
- **Avaliação qualitativa em 4 cenários (`test_instances/epi`):**
  - `andaime_2_pessoas_próximas.mp4` (`4K`, 65 amostras): `65/65` quadros com `pessoa`, `capacete` e `colete` (mediana `0.72–0.78`).
  - `fabrica_noite.mp4` (`4K` vertical, 72 amostras): `72/72` (`pessoa`/`capacete`) e `71/72` (`colete`), robusto à noite.
  - `construção_dia_pessoas_pequenas.mp4`: `25/62` frames com `pessoa` (`40%`) e `3/62` com `capacete` (`4.8%`) devido à redução `4K -> 640×640`.

### 2.4. `app-plates:1.0.0-fp16` (`640×640` — `VER5/A8`)
- **Maior vazão entre os benchmarks:** **`58.48 FPS`** (`58.59 FPS` em regime permanente), com `150` detecções em `150/150` quadros (`1,00` placa/quadro), `p50 = 60.00 ms`, `p95 = 99.00 ms` e máxima de `109.00 ms`.
- Compensa a menor resolução (`640×640`) aliada a apenas ~1 objeto por quadro e pós-processamento mínimo (`0.4 ms` no benchmark B5), mantendo estabilidade absoluta de entrega.

### 2.5. `app-industry:1.1.0-fp16` (`640×640` — `VER1/A1`): Troca por *Domain Shift* + Validação na Jetson
- **Motivação da `1.1.0`:** apesar de `mAP50=0.995` no dataset fechado da `1.0.0` (close-ups ocupando ~100% do quadro), a `1.0.0` gerava uma única bbox gigante sobre a esteira em `Esteira_Industria.mp4`. A `1.1.0` empacotou modelo de caixas em esteira em ONNX opset 12 com projeção no grafo (`Slice + ReduceMax + Concat` -> `[1, 5, 8400]`) para a classe oficial `peca`.
- **Resultado na Jetson (`app-industry-1.1.0-fp16`):** compilada e executada em `FP16` entregando **`36.34 FPS`** (`36.25 FPS` permanente), com a **menor latência E2E da bateria (`22.75 ms` média, `p50 = 19.00 ms`, `p95 = 27.00 ms`)** e **`593` detecções individuais em `150/150` quadros (`~3,95` caixas/quadro)**.
- **Por que `36.34 FPS` com `p50 = 19 ms`?** A arquitetura `1.1.0` gera mais caixas candidatas por quadro (~4 objetos/frame) e o vídeo de entrada possui mais resolução/custo de decodificação frente ao de placas, ao mesmo tempo que cada quadro sai do pipeline com menor tempo em fila de buffer (`19 ms` mediana).

---

## 3. Telemetria Pendente (Fora de Escopo do Kafka)

- **Uso de VRAM por engine (`gpu_memory_mb`):** mantido como `null` nos `run.json` pois o benchmark via Kafka mede throughput, lacunas e latência E2E, não expondo leituras locais do `tegrastats` na placa. Na prática, o orquestrador FIFO do `I1` garante apenas 1 engine carregada por vez (`release()` antes do próximo `load()`), operando com `0` reinícios por OOM na placa.
