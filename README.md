# Alzheimer's MRI Classification: an audit of a leaky benchmark

This repository began as a CNN that reported **97.96% accuracy** at detecting
very mild dementia from brain MRI slices. That number was wrong.

Three separate forms of label leakage were inflating it. After correcting all
three, the honest result is that **this dataset and model cannot demonstrate
dementia detection at all**: 16 of 25 held-out patients classified correctly,
against a 15 of 25 majority-class baseline, Fisher exact p = 0.21.

**This is not a new discovery.** Leakage in this Kaggle benchmark is already
documented in the literature; see "Relation to prior work" below. What this
repository offers is an independent audit carried out from scratch, including
recovering the hidden patient structure from pixel data alone, and a result
reported at the correct unit of analysis. Every script reproduces.

## The three leaks

### 1. The test set was never held out

`dataset.py` called `random_split` with no fixed seed, and `train.py` and
`evaluate.py` each called it separately. Every run drew a different split, so
most images the model was scored on had already been trained on.

**Corrected accuracy: 97.96% → 65.07%**

### 2. The dataset is pre-augmented

Of the 24,000 files, 18,560 have UUID names and are augmented copies
generated from the 5,440 originals. Augmented copies of one scan land on
both sides of any image-level split, so a fixed seed does not help.

Proving it needed a control, because two different brain MRIs already
correlate highly. Images were reduced to 64x64, mean-centred and normalised,
then matched by correlation. `audit_dataset.py` reproduces this.

| Best-match correlation | Augmented images | Control originals |
| :--- | ---: | ---: |
| r > 0.9999 | 7.8% | 0.0% |
| r > 0.999 | 16.2% | 0.0% |
| r > 0.995 | 19.6% | 2.2% |

Training on originals only, with augmentation applied inside the training
loop, and fine-tuning a pretrained ResNet18 gave **99.33% validation balanced
accuracy**. That was the clue that something was still wrong.

### 3. The 5,440 "originals" are 170 patients, not 5,440 brains

A result that good on a task this hard deserved suspicion, so it got a
sanity check: **1-nearest-neighbour on raw downsampled pixels, with no
learning at all, scored 99.75% on the same split.** 87.6% of validation
images had a training image at r > 0.99. The split was being solved by
matching near-identical pictures.

Clustering the originals by pixel correlation at r > 0.985 gave an
unambiguous structure: **exactly 170 groups of exactly 32 images, every group
purely one class.** 170 x 32 = 5,440. These are 170 patients with 32 MRI
slices each, 70 Demented and 100 NonDemented.

The file names encode it, read the right way round: in `26 (44).jpg` the
number in parentheses is the patient and the leading number is the slice
index. `recover_subjects.py` reconstructs the grouping.

A random image-level split therefore put 31 slices of a patient in training
and the rest in test. The model was recognising patients, and dementia status
came along for free because each patient carries one label.

## The honest result

Split by patient (120 train, 25 validation, 25 test), fine-tuned ResNet18,
evaluated at patient level by pooling each patient's 32 slices.

| Unit of analysis | Result |
| :--- | :--- |
| Slices (n = 800) | 65.62% accuracy, 68.44% balanced accuracy |
| **Patients (n = 25)** | **16/25 = 64.0%**, 95% CI 44.5% to 79.8% |
| Majority-class baseline | 15/25 = 60.0% |
| Fisher exact test | **p = 0.21** |

Per class: 8 of 10 Demented patients correct, 8 of 15 NonDemented.

The slice-level figure looks more convincing than it is, because 800 slices
from 25 patients are not 800 independent samples. The patient is the
independent unit, and it is also what a clinician diagnoses.

**The model beats the baseline by one patient.** At n = 25 the study has only
37% power to detect a true 67% effect, so this is not evidence of absence
either. It is an underpowered experiment, and about 100 test patients would
be needed for 95% power.

## Relation to prior work

The leakage described here is known. This audit was done independently, and
the agreement with published descriptions is what makes it checkable rather
than novel.

- The patient structure recovered here by clustering matches the literature.
  Mahmud et al. (PMC12259834) describe the source dataset as "6400
  T1-weighted MRI images... of 200 anonymous patients, in which each subject
  has 32 horizontal brain slices." Per-class subject counts reported elsewhere
  (JASTT, 2026) give 100 Non-Demented and 70 Very Mild Demented, which is
  exactly the 170 subjects recovered here from pixel correlation alone.
- A 2026 preprint (preprints.org 202610.2321) applies the same remedy,
  grouping near-duplicate images by embedding similarity and splitting at
  group level, and reports that a random split places a near-copy of 35.0% of
  test images in the training set.
- A six-model benchmark (Mach. Learn. Knowl. Extr. 8(11):344) retains this
  dataset "only as a sanity check... because it carries no subject
  identifiers and is therefore open to image-level leakage," noting that the
  near-perfect scores obtained on it "are inflated by leakage."
- Other public work reaches the stronger conclusion that the missing patient
  identifiers make the dataset "unusable for research"
  (github.com/genandlam/kaggle-alzheimer-mri).

Papers using this benchmark nonetheless commonly report 97-99%. The three
leaks above are sufficient to produce those numbers without any clinical
signal, and none is visible unless specifically looked for.

## What is and is not claimed here

Claimed: an independent, reproducible audit; recovery of the 170-subject
structure from pixels with no metadata; a patient-level result with an
interval, a significance test and a power calculation.

Not claimed: a novel finding, a new method, or a model with clinical value.

## Reproducing the audit

```bash
pip install -r requirements.txt

python3 audit_dataset.py        # leak 2: augmented copies, with a control
python3 recover_subjects.py     # leak 3: recovers the 170 patients
python3 train.py                # subject-level split, pretrained ResNet18
python3 evaluate.py             # slice-level metrics on the test split
python3 evaluate_subjects.py    # patient-level metrics with Wilson intervals
python3 explain.py              # Grad-CAM heatmap
```

## Files

| File | Purpose |
| :--- | :--- |
| `dataset.py` | Originals-only, subject-level, seeded 70/15/15 split |
| `model.py` | Pretrained ResNet18 and the original from-scratch CNN |
| `train.py` | Class-weighted loss, cosine schedule, early stopping on validation |
| `evaluate.py` | Slice-level test metrics |
| `evaluate_subjects.py` | Patient-level metrics, majority vote and mean probability |
| `audit_dataset.py` | Evidence for the pre-augmentation leak |
| `recover_subjects.py` | Recovers patient identity by clustering |
| `*_OLD.py` | Pre-correction versions, kept for comparison |

## Limitations

- 25 test patients is too few to settle the question either way.
- The positive class is built mainly from files named `verymildDem*`, so the
  task is *very mild* dementia versus none, harder than the "demented versus
  not" framing the original README implied.
- Single 2D slices discard the volumetric information clinical assessment
  relies on.
- Grad-CAM on the corrected model attends partly to the skull outline and to
  regions outside the head entirely, rather than to the ventricles, which are
  clearly enlarged in the slice shown. That is consistent with a classifier
  that has not learned anatomy. The earlier version of this README claimed the
  heatmap showed focus on cortical atrophy and ventricular enlargement; it
  does not, and saliency maps are easy to over-read.
