Synthetic labels with KNOWN correct answers, for cross-checking the pipeline (python tools/diagnose.py <file>).
  *_img.pdf are the same labels rasterised at 150 dpi (no text layer) so they go through OCR.

A_biscuit  light background; "Net Content", "Best before 9 months", May contain nuts, "No palm oil" claim. Expect: NO ISSUES.
B_juice    "Net Volume: 200 ml", "Pkd on", "Use by 05/2027". Claim "No added preservatives" contradicts ingredient
           "Preservative (211)". Expect: REVIEW on that claim, nothing else wrong.
C_dark     light text on dark blue. Expect: NO ISSUES (text version); image version may REVIEW cholesterol / MRP confidence.
D_missing  FSSAI, MRP, customer care and allergen declaration deliberately absent while ingredients contain milk.
           Expect: FLAGs (text layer) or REVIEWs (OCR), and the milk/allergen mismatch.
