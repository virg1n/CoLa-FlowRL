# CoLa-FlowRL: Block-Level Continuous Diffusion RL (DiffusionNFT) for Nemotron-Labs-Sigma

Реализация иерархического **Block-Level Continuous Diffusion RL** на базе **Nemotron-Labs-Sigma-3B** с **DiffusionNFT** в качестве основного objective, **Stream-Gated LoRA**, **KV-shared блочным ветвлением**, **категориальной KL-регуляризацией** и опциональным **контекстным критиком**.

---

## Что реализовано

- **Корректная загрузка Sigma-3B и генерация** ([sigma_adapter.py](file:///c:/Users/bogda/github/CoLa-FlowRL/src/cdlm_rl/sigma_adapter.py)):
  - Восстановление `projected_bernstein` расписания шума из `safetensors` и удержание малых диффузионных модулей (`gamma_bounds`, `noise_schedule`, `replaid_*`) в `float32`;
  - Реинициализация non-persistent RoPE `inv_freq` под `transformers >= 5`;
  - NaN-безопасная маска при left-padding в батчевой оценке.
- **Stream-Gated LoRA** ([lora.py](file:///c:/Users/bogda/github/CoLa-FlowRL/src/cdlm_rl/lora.py)): замораживает $E$, головы декодирования и чистый AR-поток (`stream_mode="clean"`), сохраняя побитово идентичный KV-кэш префикса между $\pi_\theta$, $\pi_{\text{old}}$ и $\pi_{\text{ref}}$. Master-веса LoRA в `fp32`, forward в `bf16`, атомарное сохранение (~49 MB на чекпоинт).
- **DiffusionNFT + Категориальный KL + AWR** ([losses.py](file:///c:/Users/bogda/github/CoLa-FlowRL/src/cdlm_rl/losses.py)):
  - $\Delta_\theta = \hat{x}_\theta - \hat{x}_{\text{old}}$, $\hat{x}^\pm = \hat{x}_{\text{old}} \pm \beta \Delta_\theta$
  - $\mathcal{L}_{\text{NFT}} = \rho_b \|\hat{x}^+ - x_0\|^2 + (1-\rho_b) \|\hat{x}^- - x_0\|^2$, $\rho_b = \frac{1 + A_b}{2}$
  - $D_{\text{KL}}(p_\theta \,\Vert\, p_{\text{ref}})$ на логитах словаря + L2-якорь в $\mathbb{R}^{16}$.
- **KV-Shared Блочное ветвление с per-row сидами и компакцией по EOS** ([rollout.py](file:///c:/Users/bogda/github/CoLa-FlowRL/src/cdlm_rl/rollout.py)): роллауты корней ($G_{\text{root}} = 4$), выбор границ блоков с высокой неопределённостью, параллельное ветвление $K = 4$ продолжений с общим KV-кэшем префикса, динамическое удаление завершившихся строк из батча по EOS и учёт равного бюджета токенов / NFE.
- **Оффлайн-датасеты и верификатор** ([data.py](file:///c:/Users/bogda/github/CoLa-FlowRL/src/cdlm_rl/data.py), [math_verifier.py](file:///c:/Users/bogda/github/CoLa-FlowRL/src/cdlm_rl/verifiers/math_verifier.py)): по умолчанию **MATH L3–L5** (`math_l35`, исключая `dev_ids.json`), автопоиск готовых JSONL-файлов в `data/` или `../EBG/data/`, поддержка `math_verify` (при наличии `.pylib/`).
- **Периодическая оценка каждые 3 часа + быстрые пробы + `STOP`** ([evaluator.py](file:///c:/Users/bogda/github/CoLa-FlowRL/src/cdlm_rl/evaluator.py), [trainer.py](file:///c:/Users/bogda/github/CoLa-FlowRL/src/cdlm_rl/trainer.py)): полная парная оценка каждые `3.0` часа wall-clock + быстрые пробы каждые `50` шагов, грациозная остановка через `touch runs/STOP`, жёсткий лимит диска `< 9 GB`.

---

## 4 параллельных эксперимента (4× RTX 6000 Ada 48GB)

| GPU | Конфиг | Метод | Бюджет роллаута | Что проверяем |
|---|---|---|---|---|
| 0 | `configs/exp0_seq_nft_kl.yaml` | Sequence-level + DiffusionNFT + Cat-KL | $G = 8$ полных траекторий | Sequence-level бейзлайн |
| 1 | `configs/exp1_block_nft_kl.yaml` | **Block-level + DiffusionNFT + Cat-KL** | $G_{\text{root}} = 4 + 1 \times K=4$ | **Основной метод** |
| 2 | `configs/exp2_block_awr_kl.yaml` | Block-level + AWR + Cat-KL | $G_{\text{root}} = 4 + 1 \times K=4$ | DiffusionNFT vs AWR |
| 3 | `configs/exp3_block_nft_nokl.yaml` | Block-level + DiffusionNFT (без Cat-KL) | $G_{\text{root}} = 4 + 1 \times K=4$ | Важность категориального KL |

Вторая волна абляций: `configs/exp4_block_nft_critic.yaml` (контекстный критик $Q_\eta$), `configs/exp5_block_nft_full_lora.yaml` (`stream_gated: false`).

---

## Запуск на сервере после `git pull`

Скрипт `scripts/launch_4gpu.sh` автоматически находит `../dlm24/.venv/bin/python` и веса `../dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct` (при необходимости переопределяются через `PYTHON=...` и `MODEL_PATH=...`, а оффлайн-датасеты подхватываются из `data/` или `../EBG/data/` или через `DATA_DIR=...`).

1. Быстрый smoke-test (~30 сек) на реальных весах Sigma-3B:
   ```bash
   bash scripts/launch_4gpu.sh --smoke
   ```
   *(или напрямую: `python3 scripts/smoke_test.py --model_path /path/to/Nemotron-Labs-Sigma-3B-instruct`)*

2. Запуск всех 4 экспериментов параллельно на 4 GPU (со ступенчатым стартом 15с для 100GB RAM):
   ```bash
   bash scripts/launch_4gpu.sh --bg
   ```
   *(Для GSM8K вместо MATH L3–L5 передайте в `scripts/train.py` `--override data.dataset=gsm8k`.)*

3. Мониторинг прогресса, Pass@1, $\Delta\text{vs Step0}$, KL-дрейфа, токенов, NFE и диска:
   ```bash
   bash scripts/launch_4gpu.sh --status
   ```

4. Грациозная остановка с сохранением финальной оценки и `final_adapter.pt`:
   ```bash
   touch runs/STOP
   ```

### Запуск v2-экспериментов (MATH L4–L5, `lr=8e-5` для NFT, `prompts_per_step=4`, Step-0 Full@128)
```bash
bash scripts/launch_4gpu_v2.sh nvidia/Nemotron-Labs-Sigma-3B-instruct --bg
bash scripts/launch_4gpu_v2.sh --status
```
