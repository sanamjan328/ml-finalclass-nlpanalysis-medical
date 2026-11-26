# RQ2 sample: equal-count baselines and other classifiers

Patients 200. Sentences 4,615. View A, k 2,000. Seeds 6601, 6602.
Columns come from the saved search masks. Chi-squared, mutual information, and L1 logistic keep the same number of columns as that mask and are fit on the seed's training patients. Each classifier is then scored on the held-out patients.
Gap versus all-k is that classifier's own change. Gap versus the SVM is that change minus the linear SVM's change on the same mask.

## Seed 6601

L1 ranking iterations 8000, converged False.

| Mask | Columns | Classifier | Macro-F1 | Gap vs all-k | Gap vs SVM | Converged |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| all_k | 2000 | linear_svc | 0.5061 | 0.0000 | 0.0000 | True |
| all_k | 2000 | logistic_l1 | 0.3088 | 0.0000 | 0.0000 | False |
| all_k | 2000 | logistic_l2 | 0.4616 | 0.0000 | 0.0000 | False |
| all_k | 2000 | complement_nb | 0.4624 | 0.0000 | 0.0000 | True |
| all_k | 2000 | lgbm | 0.4673 | 0.0000 | 0.0000 | True |
| bpso | 128 | linear_svc | 0.5226 | 0.0165 | 0.0000 | True |
| bpso | 128 | logistic_l1 | 0.3910 | 0.0822 | 0.0657 | False |
| bpso | 128 | logistic_l2 | 0.4046 | -0.0570 | -0.0736 | False |
| bpso | 128 | complement_nb | 0.4499 | -0.0125 | -0.0290 | True |
| bpso | 128 | lgbm | 0.4945 | 0.0272 | 0.0107 | True |
| bpso_chi2 | 128 | linear_svc | 0.4711 | -0.0350 | 0.0000 | True |
| bpso_chi2 | 128 | logistic_l1 | 0.4022 | 0.0934 | 0.1284 | False |
| bpso_chi2 | 128 | logistic_l2 | 0.3966 | -0.0650 | -0.0300 | False |
| bpso_chi2 | 128 | complement_nb | 0.3992 | -0.0632 | -0.0282 | True |
| bpso_chi2 | 128 | lgbm | 0.4530 | -0.0143 | 0.0207 | True |
| bpso_mutual_info | 128 | linear_svc | 0.4848 | -0.0213 | 0.0000 | True |
| bpso_mutual_info | 128 | logistic_l1 | 0.3496 | 0.0408 | 0.0620 | False |
| bpso_mutual_info | 128 | logistic_l2 | 0.3765 | -0.0851 | -0.0638 | False |
| bpso_mutual_info | 128 | complement_nb | 0.4414 | -0.0210 | 0.0003 | True |
| bpso_mutual_info | 128 | lgbm | 0.4741 | 0.0068 | 0.0281 | True |
| bpso_l1_logistic | 128 | linear_svc | 0.4526 | -0.0535 | 0.0000 | True |
| bpso_l1_logistic | 128 | logistic_l1 | 0.2554 | -0.0534 | 0.0001 | False |
| bpso_l1_logistic | 128 | logistic_l2 | 0.3967 | -0.0649 | -0.0114 | False |
| bpso_l1_logistic | 128 | complement_nb | 0.4032 | -0.0592 | -0.0057 | True |
| bpso_l1_logistic | 128 | lgbm | 0.4474 | -0.0199 | 0.0335 | True |
| gwo | 122 | linear_svc | 0.5047 | -0.0014 | 0.0000 | True |
| gwo | 122 | logistic_l1 | 0.4491 | 0.1403 | 0.1417 | False |
| gwo | 122 | logistic_l2 | 0.3785 | -0.0831 | -0.0817 | False |
| gwo | 122 | complement_nb | 0.4739 | 0.0115 | 0.0129 | True |
| gwo | 122 | lgbm | 0.5012 | 0.0339 | 0.0352 | True |
| gwo_chi2 | 122 | linear_svc | 0.4707 | -0.0354 | 0.0000 | True |
| gwo_chi2 | 122 | logistic_l1 | 0.4372 | 0.1283 | 0.1637 | False |
| gwo_chi2 | 122 | logistic_l2 | 0.4393 | -0.0222 | 0.0131 | False |
| gwo_chi2 | 122 | complement_nb | 0.4008 | -0.0616 | -0.0262 | True |
| gwo_chi2 | 122 | lgbm | 0.4434 | -0.0239 | 0.0115 | True |
| gwo_mutual_info | 122 | linear_svc | 0.4807 | -0.0254 | 0.0000 | True |
| gwo_mutual_info | 122 | logistic_l1 | 0.4212 | 0.1124 | 0.1377 | False |
| gwo_mutual_info | 122 | logistic_l2 | 0.4534 | -0.0082 | 0.0171 | False |
| gwo_mutual_info | 122 | complement_nb | 0.4477 | -0.0147 | 0.0107 | True |
| gwo_mutual_info | 122 | lgbm | 0.4724 | 0.0051 | 0.0304 | True |
| gwo_l1_logistic | 122 | linear_svc | 0.4537 | -0.0524 | 0.0000 | True |
| gwo_l1_logistic | 122 | logistic_l1 | 0.4043 | 0.0955 | 0.1478 | False |
| gwo_l1_logistic | 122 | logistic_l2 | 0.3581 | -0.1035 | -0.0511 | False |
| gwo_l1_logistic | 122 | complement_nb | 0.3975 | -0.0648 | -0.0125 | True |
| gwo_l1_logistic | 122 | lgbm | 0.4498 | -0.0176 | 0.0348 | True |
| random_search | 106 | linear_svc | 0.5185 | 0.0124 | 0.0000 | True |
| random_search | 106 | logistic_l1 | 0.4191 | 0.1103 | 0.0978 | False |
| random_search | 106 | logistic_l2 | 0.4338 | -0.0278 | -0.0402 | False |
| random_search | 106 | complement_nb | 0.4840 | 0.0217 | 0.0092 | True |
| random_search | 106 | lgbm | 0.4505 | -0.0168 | -0.0292 | True |
| random_search_chi2 | 106 | linear_svc | 0.4689 | -0.0372 | 0.0000 | True |
| random_search_chi2 | 106 | logistic_l1 | 0.4461 | 0.1373 | 0.1745 | False |
| random_search_chi2 | 106 | logistic_l2 | 0.2753 | -0.1863 | -0.1491 | False |
| random_search_chi2 | 106 | complement_nb | 0.4042 | -0.0582 | -0.0210 | True |
| random_search_chi2 | 106 | lgbm | 0.4448 | -0.0225 | 0.0147 | True |
| random_search_mutual_info | 106 | linear_svc | 0.4857 | -0.0204 | 0.0000 | True |
| random_search_mutual_info | 106 | logistic_l1 | 0.3681 | 0.0592 | 0.0796 | False |
| random_search_mutual_info | 106 | logistic_l2 | 0.4184 | -0.0432 | -0.0228 | False |
| random_search_mutual_info | 106 | complement_nb | 0.4316 | -0.0308 | -0.0104 | True |
| random_search_mutual_info | 106 | lgbm | 0.4725 | 0.0052 | 0.0256 | True |
| random_search_l1_logistic | 106 | linear_svc | 0.4544 | -0.0517 | 0.0000 | True |
| random_search_l1_logistic | 106 | logistic_l1 | 0.2731 | -0.0358 | 0.0160 | False |
| random_search_l1_logistic | 106 | logistic_l2 | 0.4052 | -0.0564 | -0.0047 | False |
| random_search_l1_logistic | 106 | complement_nb | 0.3978 | -0.0646 | -0.0129 | True |
| random_search_l1_logistic | 106 | lgbm | 0.4425 | -0.0248 | 0.0270 | True |

## Seed 6602

L1 ranking iterations 8000, converged False.

| Mask | Columns | Classifier | Macro-F1 | Gap vs all-k | Gap vs SVM | Converged |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| all_k | 2000 | linear_svc | 0.4942 | 0.0000 | 0.0000 | True |
| all_k | 2000 | logistic_l1 | 0.4016 | 0.0000 | 0.0000 | False |
| all_k | 2000 | logistic_l2 | 0.3734 | 0.0000 | 0.0000 | False |
| all_k | 2000 | complement_nb | 0.4561 | 0.0000 | 0.0000 | True |
| all_k | 2000 | lgbm | 0.4655 | 0.0000 | 0.0000 | True |
| bpso | 93 | linear_svc | 0.5084 | 0.0142 | 0.0000 | True |
| bpso | 93 | logistic_l1 | 0.2016 | -0.2000 | -0.2142 | False |
| bpso | 93 | logistic_l2 | 0.0202 | -0.3532 | -0.3674 | False |
| bpso | 93 | complement_nb | 0.4678 | 0.0117 | -0.0025 | True |
| bpso | 93 | lgbm | 0.4380 | -0.0275 | -0.0416 | True |
| bpso_chi2 | 93 | linear_svc | 0.4363 | -0.0578 | 0.0000 | True |
| bpso_chi2 | 93 | logistic_l1 | 0.2016 | -0.2000 | -0.1422 | False |
| bpso_chi2 | 93 | logistic_l2 | 0.3755 | 0.0020 | 0.0599 | False |
| bpso_chi2 | 93 | complement_nb | 0.3863 | -0.0698 | -0.0120 | True |
| bpso_chi2 | 93 | lgbm | 0.4128 | -0.0527 | 0.0052 | True |
| bpso_mutual_info | 93 | linear_svc | 0.4661 | -0.0281 | 0.0000 | True |
| bpso_mutual_info | 93 | logistic_l1 | 0.4498 | 0.0482 | 0.0763 | False |
| bpso_mutual_info | 93 | logistic_l2 | 0.3932 | 0.0198 | 0.0479 | False |
| bpso_mutual_info | 93 | complement_nb | 0.4067 | -0.0495 | -0.0214 | True |
| bpso_mutual_info | 93 | lgbm | 0.4452 | -0.0203 | 0.0078 | True |
| bpso_l1_logistic | 93 | linear_svc | 0.4659 | -0.0283 | 0.0000 | True |
| bpso_l1_logistic | 93 | logistic_l1 | 0.4326 | 0.0310 | 0.0593 | False |
| bpso_l1_logistic | 93 | logistic_l2 | 0.2616 | -0.1118 | -0.0836 | False |
| bpso_l1_logistic | 93 | complement_nb | 0.4036 | -0.0526 | -0.0243 | True |
| bpso_l1_logistic | 93 | lgbm | 0.4586 | -0.0069 | 0.0214 | True |
| gwo | 105 | linear_svc | 0.5051 | 0.0109 | 0.0000 | True |
| gwo | 105 | logistic_l1 | 0.4460 | 0.0444 | 0.0334 | False |
| gwo | 105 | logistic_l2 | 0.4495 | 0.0761 | 0.0652 | False |
| gwo | 105 | complement_nb | 0.4657 | 0.0096 | -0.0013 | True |
| gwo | 105 | lgbm | 0.4988 | 0.0333 | 0.0224 | True |
| gwo_chi2 | 105 | linear_svc | 0.4518 | -0.0424 | 0.0000 | True |
| gwo_chi2 | 105 | logistic_l1 | 0.4287 | 0.0271 | 0.0695 | False |
| gwo_chi2 | 105 | logistic_l2 | 0.2831 | -0.0904 | -0.0480 | False |
| gwo_chi2 | 105 | complement_nb | 0.3957 | -0.0604 | -0.0180 | True |
| gwo_chi2 | 105 | lgbm | 0.4253 | -0.0402 | 0.0022 | True |
| gwo_mutual_info | 105 | linear_svc | 0.4650 | -0.0292 | 0.0000 | True |
| gwo_mutual_info | 105 | logistic_l1 | 0.4375 | 0.0359 | 0.0651 | False |
| gwo_mutual_info | 105 | logistic_l2 | 0.4403 | 0.0669 | 0.0961 | False |
| gwo_mutual_info | 105 | complement_nb | 0.4233 | -0.0329 | -0.0037 | True |
| gwo_mutual_info | 105 | lgbm | 0.4472 | -0.0183 | 0.0109 | True |
| gwo_l1_logistic | 105 | linear_svc | 0.4631 | -0.0311 | 0.0000 | True |
| gwo_l1_logistic | 105 | logistic_l1 | 0.4157 | 0.0141 | 0.0452 | False |
| gwo_l1_logistic | 105 | logistic_l2 | 0.3826 | 0.0092 | 0.0403 | False |
| gwo_l1_logistic | 105 | complement_nb | 0.4206 | -0.0355 | -0.0044 | True |
| gwo_l1_logistic | 105 | lgbm | 0.4751 | 0.0096 | 0.0407 | True |
| random_search | 97 | linear_svc | 0.4949 | 0.0007 | 0.0000 | True |
| random_search | 97 | logistic_l1 | 0.4693 | 0.0677 | 0.0670 | False |
| random_search | 97 | logistic_l2 | 0.0106 | -0.3628 | -0.3635 | False |
| random_search | 97 | complement_nb | 0.4777 | 0.0215 | 0.0209 | True |
| random_search | 97 | lgbm | 0.4598 | -0.0057 | -0.0064 | True |
| random_search_chi2 | 97 | linear_svc | 0.4380 | -0.0562 | 0.0000 | True |
| random_search_chi2 | 97 | logistic_l1 | 0.2382 | -0.1634 | -0.1072 | False |
| random_search_chi2 | 97 | logistic_l2 | 0.4117 | 0.0383 | 0.0945 | False |
| random_search_chi2 | 97 | complement_nb | 0.3863 | -0.0698 | -0.0136 | True |
| random_search_chi2 | 97 | lgbm | 0.4120 | -0.0535 | 0.0028 | True |
| random_search_mutual_info | 97 | linear_svc | 0.4694 | -0.0248 | 0.0000 | True |
| random_search_mutual_info | 97 | logistic_l1 | 0.2895 | -0.1121 | -0.0873 | False |
| random_search_mutual_info | 97 | logistic_l2 | 0.4320 | 0.0586 | 0.0835 | False |
| random_search_mutual_info | 97 | complement_nb | 0.4064 | -0.0498 | -0.0249 | True |
| random_search_mutual_info | 97 | lgbm | 0.4425 | -0.0230 | 0.0018 | True |
| random_search_l1_logistic | 97 | linear_svc | 0.4621 | -0.0321 | 0.0000 | True |
| random_search_l1_logistic | 97 | logistic_l1 | 0.4162 | 0.0146 | 0.0467 | False |
| random_search_l1_logistic | 97 | logistic_l2 | 0.2409 | -0.1325 | -0.1004 | False |
| random_search_l1_logistic | 97 | complement_nb | 0.4225 | -0.0336 | -0.0015 | True |
| random_search_l1_logistic | 97 | lgbm | 0.4708 | 0.0053 | 0.0374 | True |
