# Argument recoverability: cross-fit (3,884 training clips)

Gold text and gold calls are used for scoring only. Name candidates come from `ToolEnv.get_state()` on the train split (offline upper bound).

## Number and time arguments (derivable from speech by the parser)

| Kind | Targets | Baseline any | Baseline top-1 | Module any | Module top-1 | False fixes on gold text |
|---|---:|---:|---:|---:|---:|---:|
| all | 303 | 79.5% (241/303) | 77.6% (235/303) | 92.1% (279/303) | 89.8% (272/303) | 0.0% (0/260) |
| number | 135 | 87.4% (118/135) | 87.4% (118/135) | 91.9% (124/135) | 91.9% (124/135) | 0.0% (0/132) |
| time | 168 | 73.2% (123/168) | 69.6% (117/168) | 92.3% (155/168) | 88.1% (148/168) | 0.0% (0/128) |

## Contact names (`contacts.search.query`), thresholds {'hi': 0.6, 'lo': 0.4, 'margin': 0.0}

| Slots | Gold name in the contact list | ASR span already exact | Module top-1 correct | Module says use_top | use_top correct | use_top wrong | Final correct (use_top replaces the span) | False fixes on gold names |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 156 | 100.0% (156/156) | 89.1% (139/156) | 98.7% (154/156) | 154 | 152 | 2 | 97.4% (152/156) | 0.0% (0/156) |
