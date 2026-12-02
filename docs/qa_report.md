# Quality report

All retained image pairs pass shape, alignment, data type, mask, radiometry and date checks.

          chips  mean_change_frac  mean_baseline_iou
hazard                                              
flood      1505          0.072657           0.863107
storm        70          0.036097           0.246820
volcano      15          0.322418           0.333867
wildfire   2260          0.274063           0.852328

Suspect events (mean baseline IoU below 0.05): 3

Weak labels are derived from the spectral baseline, so their baseline IoU is circular and is not independent validation.
