# DBC: note di progetto (aggiornate al 31/12/2026)

## Cosa dobbiamo fare
- **Fase 1:** addestrare encoder + SAC con DBC su `walker walk`.
- **Fase 2:** congelare l'encoder e addestrare un nuovo SAC sul task target (proposta: `walker stand`; `run` come extra), **sempre con i cerchi** sullo sfondo.
- **3 condizioni** per l'encoder: senza distrattori, con i cerchi, con Distracting Control Suite (DCS). **3 seed** ciascuna.
- **Riferimento:** SAC da pixel, da zero.
- Secondo task e altri distrattori sono extra.
- Nella mail di risposta vanno indicati gli step per l'encoder e per il SAC, uguali in tutte le condizioni. Si risponde **solo a quella mail**: niente nuove mail, form o altri indirizzi.

## Piano dei run
- Encoder **400.000** step, SAC target **200.000** step (proposta, da confermare dopo il primo run).
- **21 run** (9 encoder, 9 SAC target, 3 riferimenti): circa **65–80 ore** con due portatili in parallelo.
- Ogni PC fa **tutte e tre le condizioni dello stesso seed**: 2 seed sulla RTX 5070, 1 sulla 4050.
- I nostri step sono azioni: con `action_repeat 2`, 400.000 step = 800.000 *environment steps*.

## Stato
- Codice pronto e su GitHub (commit `2880b01`). Fase 2 collaudata per 3.000 step: l'encoder resta identico.
- **Nessun run da 400.000 step ancora fatto.** L'unico run valido (100.000 step, `log_diag_ensemble`) ha dato ER 58, in linea con circa 70 dell'autrice: non dimostra ancora che impari.

## Setup
Python 3.10, poi:
```
pip install gym==0.21.0 numpy==1.23.5 dm_control==1.0.14 mujoco==2.3.7 opencv-python==4.11.0.86 imageio==2.38.0 imageio-ffmpeg==0.8.2 scipy==1.15.3 six termcolor tqdm tensorboard matplotlib
```
PyTorch: sulla 4050 `2.5.1+cu121`; sulla **5070 serve una build CUDA 12.8**. L'installazione da zero non è ancora stata provata.

## Comandi (PowerShell, dalla cartella del repo)
`python` è quello del virtualenv. Parametri comuni, **da non cambiare tra i run**:
```powershell
$common = "--encoder_type","pixel","--decoder_type","identity","--action_repeat","2","--replay_buffer_capacity","200000","--batch_size","128","--hidden_dim","1024","--critic_tau","0.01","--encoder_tau","0.05","--init_temperature","0.1","--alpha_lr","1e-4","--alpha_beta","0.5","--eval_freq","20","--num_eval_episodes","5","--save_video","--save_tb","--save_model"
$circles = "--img_source","video","--resource_files","distractors/*.mp4","--total_frames","1000"
```
**Fase 1** (senza distrattori; per la condizione cerchi aggiungere `@circles`; cambiare `--work_dir` e `--seed` a ogni run):
```powershell
python train.py @common --domain_name walker --task_name walk --agent bisim --transition_model_type ensemble --bisim_coef 0.5 --decoder_weight_lambda 1e-7 --encoder_lr 1e-3 --num_train_steps 400001 --work_dir ./log_enc_clean_s1 --seed 1
```
**Fase 2:**
```powershell
python train.py @common @circles --domain_name walker --task_name stand --agent baseline --load_encoder ./log_enc_clean_s1/model/critic_400000.pt --freeze_encoder --num_train_steps 200001 --work_dir ./log_sac_stand_clean_s1 --seed 1
```
**Riferimento:** il comando della fase 2 senza `--load_encoder` e `--freeze_encoder`.

## Cose da sapere
- **Il training non può riprendere:** PC in carica e sospensione disattivata.
- Velocità sulla 4050: circa 0,1 s per step, quindi 400.000 step = 11–12 ore.
- Pesi salvati ogni 10.000 step in `<work_dir>/model/`. L'encoder è dentro `critic_<step>.pt`. Non vanno su Git.
- Ogni run da 400.000 step occupa circa 1,4 GB.
- **Cosa guardare:** ER (eval reward). Le loss non misurano il progresso; `CLOSS` a migliaia e in crescita = fermare.
- Soglie indicative per il primo encoder: ER sopra 100–150 a 200k, sopra 250 circa a 400k.
- **Configurazione:** `ensemble`, non `probabilistic` (consiglio dell'autrice, issue GitHub #8). Le nostre 10 prove con `probabilistic` non sono andate bene.
- **Deviazioni da dichiarare:** batch 128 (script dell'autrice: 512), buffer 200.000 (paper: 1.000.000), iperparametri di `run_cluster.sh` e non della Tabella 2 del paper.
- Con 3 seed si distinguono solo differenze grandi: riportare i punteggi dei singoli seed.

## Da fare
1. Encoder di prova da 400.000 step (senza distrattori, seed 1); se va bene è già definitivo.
2. Misurare la velocità della 5070 con un run da 10.000 step.
3. Generare i video dei cerchi: ne abbiamo **1**, l'autrice ne usava 100.
4. Integrare DCS (non presente nel repo).
5. Rispondere alla mail con i numeri di step.

## Limiti noti del codice
- `--eval_resource_files` è ignorato: in valutazione si usano gli stessi video del training.
- Gli sfondi video diventano in scala di grigi.
- Il tipo di encoder `identity` (SAC da stato) non funziona senza una correzione a `encoder.py`.
