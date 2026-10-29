import json
import hashlib
import datetime
import pathlib

def main():
    protocol = {
        'protocol_version': 'step7_v1',
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'repo': r'C:\Users\Sarthak\OneDrive\Desktop\Forenix',
        'branch': 'module3-deepfake',
        'task': 'Module 3: Step 7 - Aligned Modern-Generator Training with Held-Out Generator',
        'openfake_negative_result': {
            'status': 'closed',
            'type_only_cv_auc': 0.8431,
            'image_only_metadata_dt_auc': 0.8534,
            'image_only_metadata_lr_auc': 0.8618,
            'source_from_embedding_auc': 0.9991,
            'decision': 'Excluded completely from all training, validation, tuning, and threshold selection.'
        },
        'outside_set_policy': {
            'path': r'C:\Dataset\outside',
            'rule': 'Never used for training, validation, tuning, thresholds, or model selection. Evaluated once via Group Bootstrap.'
        },
        'data_design': {
            'normalization_path_N': 'decode -> EXIF transpose -> RGB -> Step 3 detector face-centered square crop (margin 0.30, edge-replicated padding) -> resize 512x512 BICUBIC -> lossless PNG under C:\\Dataset\\aligned\\',
            'real_pool': {
                'source': 'manifest_faces.csv',
                'classes': ['ffhq', 'sg3_real', 'x140k_real'],
                'split_retention': 'Preserve existing split assignments (ids unchanged)'
            },
            'fakes': {
                'F1': {
                    'name': 'SD1.5 VAE reconstruction',
                    'description': 'Encode + decode 512x512 real crop with SD1.5 VAE (fp16)',
                    'cap_per_split': 2500,
                    'seed': 42,
                    'pair_tracking': 'pair_id links real and reconstruction; both stay in same split'
                },
                'F2': {
                    'name': 'SD-Turbo text-to-image',
                    'description': '1 step, guidance 0, 512x512, fp16',
                    'count': 1500,
                    'prompts': 'Programmatic grid of ~300 varied portrait prompts (age, gender, ethnicity, expression, lighting, background; no real names)',
                    'seed_rule': '1000 + index'
                },
                'F3': {
                    'name': 'SD1.5 text-to-image',
                    'description': '20 steps, guidance 7, 512x512, fp16, attention slicing',
                    'count': 1500,
                    'prompts': 'Same portrait grid, different seeds (2000 + index)',
                    'status': 'HELD OUT: never in train or val'
                }
            },
            'split_strategy': {
                'ratios': [0.70, 0.15, 0.15],
                'grouping': 'Grouped by pair_id, prompt string, and pHash <= 4 neighbours (no group in two splits)'
            },
            'embeddings': {
                'feature': 'harm128 CLIP ViT-B/16 concat_last4 (3072-d)',
                'path': r'C:\Dataset\embeddings\harm128_aligned',
                'augmented_copies': 'Step 5 augmentations applied to train crops; KS test p >= 0.01'
            }
        },
        'shortcut_audits': {
            'A1': 'Crop-visible statistics [crop file size, blur_lapvar, brightness, high-frequency energy ratio] real vs fake, DecisionTree depth 4 and LogReg, train -> val: AUC <= 0.65 required',
            'A2': 'Pair test: F1 real vs its own reconstruction by metadata: AUC <= 0.60 required',
            'A3': 'Content preservation: CLIP cls_proj cosine between each F1 pair > 0.90 median required',
            'A4': 'Container audit: all aligned images identical container after N (PNG, 512x512, 8-bit RGB, sRGB/none, no EXIF)',
            'A5': 'Source-from-embedding among reals (ffhq/sg3/x140k) accuracy, reported'
        },
        'candidates': {
            'C1': 'Logistic regression on harm128 concat_last4, C in {0.001, 0.01, 0.1}, class_weight balanced, trained on old train + aligned train (F1, F2) + augmented copies, sample-weighted across old reals, aligned reals, old fakes, aligned fakes',
            'C2': 'LoRA fine-tune of CLIP ViT-B/16 vision tower (peft rank 8 on q,v of last 4 blocks, lr 1e-4, <=5 epochs) ONLY if C1 fails validation gates'
        },
        'validation_gates': {
            'aligned_val_auc': 0.95,
            'val_sg3_auc': 0.975,
            'val_x140k_auc': 0.95,
            'mean_degraded_val_auc': 0.93
        },
        'pre_registered_evaluation_gates': {
            'PG1': 'held-out generator F3: AUC lower 95% CI >= 0.85',
            'PG2': 'old domain: test_indist and test_xgen AUC drop <= 0.01 vs Step 5 aug model',
            'PG3': 'degradation: mean validation AUC over JPEG q60, q40, downscale 0.5, blur 1.0 >= 0.93',
            'PG4': 'outside (existing set, group bootstrap): reported only, never a gate; reading rule: \"generalizes to my outside images\" only if lower CI of AUC > 0.70 AND screenshot-only AUC > 0.70, otherwise write \"not reliably detected\"',
            'PG5': 'shuffled-label control, 10 seeds, mean in [0.47, 0.53] on every set'
        },
        'scope_definition': {
            'generators_validated': ['StyleGAN family (old data)', 'SD-Turbo', 'SD1.5 (held-out)', 'SD-VAE reconstructions'],
            'all_other_generators': 'not validated'
        }
    }

    target = pathlib.Path(r'C:\Dataset\trained\step7_protocol.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(protocol, indent=2)
    target.write_text(json_text, encoding='utf-8')

    sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    print('Wrote:', target)
    print('SHA256:', sha256)

if __name__ == '__main__':
    main()
