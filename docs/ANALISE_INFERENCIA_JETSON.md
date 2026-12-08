# Análise de Inferência na Jetson Orin Nano — Artefatos B5 (MOD-1)

**Disciplina:** ODS 2026/2 (UFSJ) — Squad MOD-1 (`B5` + `I1`)  
**Hardware alvo:** NVIDIA Jetson Orin Nano 8GB (JetPack r36.4.0 · TensorRT FP16 via runtime `P2`)  
**Hardware de referência B5 (Desenvolvimento):** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`quantization_report.json`)

Este documento consolida as métricas de acurácia e quantização geradas no `B5` com as medições reais coletadas na **Jetson Orin Nano** durante a integração com o `I1` e as demonstrações no Kafka da nuvem (`34.66.235.91:9093`). Itens que não puderam ser medidos em sessão isolada antes do desligamento da placa permanecem explicitamente marcados.

---

## 1. Comparativo Consolidado por Artefato (`B5` vs. Jetson `P2/TensorRT FP16`)

| Aplicação / Squad | Artefato Ativo | Entrada | Métrica B5 (RTX 3050 `FP16`) | Medição Real na Jetson (`P2` TensorRT `FP16`) | Status / Observações |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Esporte (`A4` / `INV1`)** | `app-sports:1.2.0` | `1280×1280` | `mAP50=0.9582` · `16.31 ms` (`61.3 FPS`) | **Sem prefetch (02/12):** `150` quadros em `21 s` (aprox. ~20 FPS em regime relatado por `A4`)<br>**Com prefetch CPU\|\|GPU (03/12):** **`40.00 FPS`** (`40.24 FPS` regime permanente; `39.16 FPS` no consumidor Kafka); latência E2E média **`94.13 ms`** (`p50 87.00 ms` · `p95 145.00 ms` · máx `148.00 ms`); `150/150` frames, `0` lacunas | **Validado fim a fim (`A4` + `I1` + `I2`).** Paralelismo CPU\|\|GPU dobrou o FPS real em `1280×1280`. |
| **EPI (`A5` / `VER3`, `A3` / `VER6`)** | `app-epi:1.0.0` | `640×640` | `mAP50=0.9512` · `8.45 ms` (`118.3 FPS`) | **MP4 `VER3_epi_64s.mp4` (`1920×1080`, `600` frames, 04/12):** **`78.3 FPS`** (`7.66 s`) · `decode=7.1 ms`, `pre=4.6 ms`, **`infer=9.2 ms`**, `pub=1.2 ms`<br>**Sessão completa `cam-epi`:** `1536` quadros processados até `frame=1535` (`seq=1532`) | **Validado fim a fim (`VER3` + `A5` + `VER6`).** A alta vazão (`78.3 FPS`) exigiu correção de pacing em `realtime_sync` no `I1` para respeitar os `24 FPS` do vídeo. |
| **Placas (`A8` / `VER5`)** | `app-plates:1.0.0` | `640×640` | `mAP50=0.9950` · `9.18 ms` (`108.9 FPS`) | **Sessão `VER5` no `I1` (03/12):** `15/15` quadros publicados com `app-plates-1.0.0-fp16` (`placa_1L_BR` detectada em sequência contínua)<br>**Referência contínua `I7` na mesma placa (`inf_a8`, 02/12):** `0.1–0.2 s` captura→publicação, `2652` ciclos sem reinício | **Validado funcionalmente no `I1`.** Benchmark isolado de FPS/p95 (`--role benchmark`) pendente por placa desligada. |
| **Indústria (`A1` / `VER1`)** | `app-industry:1.1.0` | `640×640` | **Substituiu `1.0.0`** (`1.0.0` tinha `mAP50=0.995` no dataset fechado, mas `8.74 ms` não refletia o domínio real) | **Validação offline `ONNX` (`Esteira_Industria.mp4`, `1280×720`, `240` frames):** `486` detecções `peca` (`>=0.50`) em `240/240` frames (média `2.02`/quadro), saída `[1, 5, 8400]` | **Pendente de `p2-build` / benchmark na Jetson (`pending_p2_compilation`)** — artefato gerado e validado localmente no pipeline `I1`, aguardando placa ligada. |

---

## 2. Análise Detalhada por Frente

### 2.1. Escolha do formato `FP16` no TensorRT (`P2`)
Os relatórios `quantization_report.json` de `B5` já demonstravam em GPU NVIDIA que a conversão `FP32 -> FP16` reduz o tamanho dos pesos em **~50%** (`21.34 MB` vs. `42.68 MB` nos modelos `640×640`; `6.09 MB` vs. `12.18 MB` no `app-sports:1.2.0`), mantém variação de `mAP@0.5` abaixo de `0.008` (`-0.0005` em EPI, `0.0` em placas, `-0.0071` em esporte) e entrega speedup de **1.48× a 1.64×**. Na Jetson Orin Nano, todas as engines compiladas operaram em `FP16` (`*-fp16`).

### 2.2. Impacto do Paralelismo CPU\|\|GPU no `app-sports:1.2.0` (`1280×1280`)
- **Cenário inicial:** a equipe de vôlei (`A4`/`INV1`) relatou entrega em torno de ~20 FPS (compatível com o aceite de 02/12 que levou ~21 s para uma sessão de 150 frames incluindo carga/processamento), forçando a equipe a desacelerar a reprodução local.
- **Após paralelização (`PrefetchedFrameIterator` + letterbox em C++/NEON):** o benchmark direto no Kafka (`demo_kafka_bus.py --role benchmark`) registrou **40.00 FPS** (**40.24 FPS** em regime permanente após o quadro 0), com **0 lacunas de sequência** em 150 quadros e latência E2E p50 de **87 ms** (p95 **145 ms**). O ganho mostra que decodificação e pré-processamento `1280×1280` estavam competindo serialmente com a inferência GPU.
- **Explicação da latência E2E (~94 ms) com cadência de 40 FPS (25 ms/quadro):** o buffer de prefetch (`prefetch_buffer=2`) mantém ~2–3 quadros em trânsito entre `captured_at` (decodificação CPU) e `published_at` (GPU + Kafka), sustentando vazão contínua de 40 FPS dentro de uma janela ponta a ponta inferior a 150 ms.

### 2.3. Desempenho do `app-epi:1.0.0` (`640×640`) e Efeito Colateral no `A5`
- Na Jetson em `FP16`, o `app-epi` alcançou **`9.2 ms` de inferência GPU** e **`78.3 FPS` totais** lendo MP4 `1080p` (`decode=7.1 ms`, `pre=4.6 ms`, `infer=9.2 ms`, `pub=1.2 ms`).
- **Descoberta operacional:** por rodar ~3,2× mais rápido que o vídeo de teste (`24 FPS`), 600 quadros eram publicados em `7.66 s` ao invés de `25 s`, impedindo a regra temporal do `A5` (*pessoa > 10 s sem capacete*). Isso levou à correção do modo `realtime_sync` em `I1/detector/ingestion.py` para aguardar o relógio monotônico quando adiantado em relação ao FPS nativo do arquivo.
- **Análise qualitativa em 4 cenários (`test_instances/epi`):**
  - `andaime_2_pessoas_próximas.mp4` (`4K`, 65 amostras): `65/65` quadros detectando `pessoa`, `capacete` e `colete` (confiança mediana `0.72–0.78`), melhor cenário completo.
  - `fabrica_noite.mp4` (`4K` vertical, 72 amostras): `72/72` (`pessoa`/`capacete`) e `71/72` (`colete`), robusto em baixa iluminação e útil para casos sem colete.
  - `3_pessoas_1_soldando_proximo.mp4`: `0/65` detecções de `colete` (vestimenta de solda sem colete padrão) e queda pontual de confiança pelo clarão da solda.
  - `construção_dia_pessoas_pequenas.mp4`: apenas `25/62` frames com `pessoa` (`40%`) e `3/62` com `capacete` (`4.8%`) devido à redução `3840×2160 -> 640×640`, evidenciando limite de escala para objetos distantes com entrada `640×640`.

### 2.4. Substituição do `app-industry` (`1.0.0` → `1.1.0`) por Descolamento de Domínio
- **Problema identificado:** apesar de `mAP50=0.995` no split interno do `dataset-app-industry:1.0.0` (composto por close-ups ocupando ~100% do quadro), a inspeção visual em vídeos reais de esteira (`Esteira_Industria.mp4` e `istockphoto-1415322893-640_adpp_is.mp4`) mostrou o modelo emitindo uma única caixa gigante cobrindo quase o quadro inteiro (`conf ~0.93–0.97`) sem separar caixas individuais.
- **Solução entregue no `B5`/`I1` (`1.1.0`):** adoção de modelo pré-treinado para caixas em esteira/depósito exportado em ONNX opset 12 com projeção no grafo (`Slice` + `ReduceMax` + `Concat`) para saída única `[1, 5, 8400]` mapeada para a classe oficial `peca`. Em `Esteira_Industria.mp4`, o artefato localizou **`486` caixas individuais em `240/240` frames** (média `2.02` caixas/frame), alinhado à fronteira arquitetural em que o `I1` localiza cada `peca` e o `I8` (`VER-1`) classifica defeitos.

---

## 3. Lacunas Conhecidas (Hardware Desligado)

1. **`app-industry:1.1.0` na Jetson:** falta executar `p2-build` para `/app/I1/artifacts/app-industry/1.1.0` e medir FPS/latência `FP16` na placa.
2. **`app-plates:1.0.0` no orquestrador `I1`:** embora validado funcionalmente em produção (`15/15` frames em 03/12), não há execução isolada do `--role benchmark` registrada em `run.json`.
3. **Uso exato de VRAM na Jetson (`gpu_memory_mb`):** mantido como `null` nos `run.json` por não termos coletado telemetria `tegrastats` isolada por engine (apenas confirmado compartilhamento estável na placa com `0` reinícios e liberação `release()` antes do próximo `load()`).
