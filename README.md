# Edge AI: browser-based facial-attribute model demonstration

An Applied Artificial Intelligence coursework project, built around local inference on a phone. Browser code uses BlazeFace for detection, MobileNetV2 for estimated age and a binary dataset gender category, and a MobileNetV2 / from-scratch CNN expression ensemble. The Kotlin Android version is an alternative build, not a verified real-device deployment. AI assistance was used to brainstorm, structure and develop the project; the recorded experiments below are historical.

**Scope and ethics.** This is an educational demonstration, not a reliable biometric identification system or an emotion detector. It estimates coarse dataset labels from facial images; it cannot establish identity, gender identity, inner emotion, or suitability for decisions about people. Use only consenting participants' images. Training data sources, published models and course materials have unresolved redistribution permissions; do not redistribute them without checking the applicable rights. No public deployment is needed to run the local demo.

## Pipeline

```mermaid
flowchart LR
    A[Locally chosen image] --> B[BlazeFace detection]
    B --> C[Expanded face crop]
    C --> D[Age / gender-label model]
    C --> E[MobileNetV2 + scratch CNN]
    E --> F[Average original + flipped predictions]
    D --> G[Local result]
    F --> G
```

## Recorded results (historical, not a new experiment)

| Task | Historical iPhone 11 Pro Safari result | Majority baseline | N |
|---|---:|---:|---:|
| Age bucket | 85% | Withheld* | 20 |
| Binary dataset gender category | 65% | 55% | 20 (11 Male, 9 Female) |
| Happy / sad expression category | 60% | 55% | 20 (11 Happy, 9 Sad) |

Source: [recorded device results](evaluation/edge_results.json), [subgroup table](evaluation/evaluation_tables.md). The age result was below the historical majority-class baseline. *The exact age baseline and age-subgroup outcomes are withheld because a small group and its complementary statistics could otherwise be inferred. The sample is small and not population representative. Age is not equivalent to exact age, dataset gender labels are not gender identity, and expression labels are not true emotional states.

| Historical iPhone Safari benchmark | Average latency (15/15 passes) |
|---|---:|
| Detection | 576.8 ms |
| Age / gender model | 219.7 ms |
| Expression ensemble | 6394.6 ms |

These are recorded v25 device measurements, not measurements of the current code, and do not imply performance on Android, other iPhones, or every browser. CPU backend selection is a stability preference after historical WebGL discrepancies, not a guarantee of numerical equality.

The earlier reported **67.60%** two-model expression score is a historical development-test result, not an independent holdout estimate; the precise original run artifact is not present at this reviewed revision. The linked [ensemble comparison JSON](training/results/expression_ensemble_comparison.json) instead records **66.68%** (66.6789667896679%) for a *different, three-model TTA combination*. It must not be cited as evidence for 67.60%. Earlier model selection examined the test split and experimental training used recall from that split; no relabelling or validation-only rerun retroactively restores independence. The versioned original JSONs are preserved. Prospective training derives weights from the training split, and prospective ensemble selection uses validation; the old test is still labelled development. Fresh independent evaluation requires a genuinely unused dataset and appropriate permissions. Neither the corrected candidate nor this README asserts a new trained score.

## Local web demo

**Public code-only demo:** run `node demo/serve.mjs` and open the printed loopback address. This is a clearly marked synthetic demo with generated colored tiles, fixed fictional outputs, and mocked model assets. It exercises Analyze, Benchmark, Evaluate, CSV export and service-worker behavior; no trained inference or accuracy claim. The actual browser application source is included, but trained weights, vendored libraries, assessment PDFs and private evaluation assets are intentionally not distributed. See [QUICKSTART](QUICKSTART.md). With separately authorized complete real assets, the full application can run from `web_app`, on localhost or a trusted HTTPS origin. The service worker installs a complete versioned bundle before activation, retains the previous bundle on failed installation, and serves one release from cache. Close all app tabs and reopen while online to activate a successfully installed update. Ordinary HTTP over a LAN IP is **online-only**, not a service-worker/offline route. Browser storage may be evicted. The reviewed synthetic local test does not establish offline behaviour on an actual iPhone.

The app has three tabs: Analyze, Benchmark (15 sequential measured passes after warmup) and Evaluate. Evaluate expects one image per CSV row with header `filename,age_group,gender,expression`; no duplicates, extras, missing or malformed labels. No upload is performed by this local JavaScript app. Export CSV is local and may contain users' filenames, so keep it private if sensitive. A long CPU inference cannot be cancelled by a timer; wait or reload the page if necessary.

## Rebuild historical tables

Run `python evaluation/generate_performance_table.py` from any working directory; this regenerates only the [recorded CPU/GPU/device table](evaluation/performance_table.md) and does not run inference or training. The CPU/GPU expression columns are historical single-model runs, not the deployed ensemble. For your own local exported evaluation CSV, `python evaluation/evaluate_20_images.py path/to/results.csv` generates `evaluation_tables.md` beside the file. Previously recorded photo-level results are retained privately, not distributed. Do not share identifiable photos or labels.

## Training source (not re-run in this review)

`training/` has deterministic dataset preparation, training, conversion and diagnostic scripts; The original training notebook is retained privately, not distributed here. The historical models and evidence are separate from prospective experiments; use a fresh private working directory, distinct output tags and independently authorized data/models. Install `training/requirements.txt` in a dedicated environment. Data-source license/consent checks are required before acquisition or redistribution; no dataset is downloaded by the local web demo.

After confirming those rights, the required UTKFace preparation sequence is `python prepare_utkface.py --build-manifest` followed by `python prepare_utkface.py --build-crops` from `training/`; the second step writes the actual train/validation/development-test arrays. FER2013 preparation uses `python prepare_fer2013.py --build-arrays`, excludes Disgust, deduplicates exact pixels, and creates a split. Subject disjointness has not been established for the age/gender split. See script `--help` for training options; the reviewed ensemble-selection script writes `expression_ensemble_validation_selection.json` rather than overwriting the earlier historical comparison. No GPU retraining, conversion or real-device evaluation is implied by these instructions.

## Release provenance

This public repository is a deliberately reconstructed source-only release of Braille Nshuti Rusingiza's historical Edge AI coursework project. The original project history and non-public research materials are retained privately; this new public history starts from the reviewed disclosure-safe source snapshot, not from an invented development timeline. AI-assisted development and review are acknowledged above. Existing upstream component credits and license notices are preserved under `third_party/`. No third-party dataset, trained weights, participant photographs, photo-level labels, course reports, or small-group outcome records are republished. The historical aggregate results are clearly labelled and do not certify new training or real-device performance.
