# TutorLens AI — Member 2

Train: 1716 | Validation: 354 | Quarantined training rows: 18
Train-only feature fitting. 124 model fits. Closed test not accessed.
Selection: lexical models by strict validation macro-F1.
Final mean validation macro-F1: 0.573214. Reload verification passed.

        family  identification  location  guidance  actionability  mean_macro_f1  mean_accuracy
      majority        0.287854  0.252632  0.235222       0.226368       0.250519       0.607345
    word_reply        0.653429  0.481946  0.551609       0.578378       0.566341       0.709746
  word_context        0.606148  0.496934  0.517601       0.524896       0.536395       0.662429
    char_reply        0.622224  0.498314  0.538010       0.559583       0.554533       0.668785
  char_context        0.558799  0.509440  0.511012       0.540165       0.529854       0.664548
   style_reply        0.519802  0.438533  0.479493       0.501794       0.484906       0.571328
run_A_selected        0.653429  0.509440  0.551609       0.578378       0.573214       0.687147

          task       family    C class_weight  macro_f1  accuracy
identification   word_reply  1.0     balanced  0.653429  0.833333
      location char_context 10.0     balanced  0.509440  0.655367
      guidance   word_reply  0.1     balanced  0.551609  0.581921
 actionability   word_reply 10.0     balanced  0.578378  0.677966

These are validation results, not independent test scores.
val_logits.csv uses normalized log-probabilities in Member 4's long-format schema;
validation_logits.csv preserves Member 2's original wide schema.
