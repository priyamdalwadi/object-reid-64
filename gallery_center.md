# Holding out the entire product category during development

Two agents reviewed this experiment before execution. [Adaptive cohort normalization](https://arxiv.org/abs/2504.04512) uses similar impostors in speaker verification. Here use only the current 22 enrolled objects as context. Our [earlier reference study](panel_norm.md) required extra reference images and divided by unstable standard deviations.

Use the original [ABO development roles](lookalikes.md) only. Hold out all three chair panels together, then table, sofa and lamp separately. Refit means, scaler and within-panel logistic model on remaining training roles only. Use remaining calibration roles only for thresholds. Evaluate excluded panels on their evaluation roles only. Keep the 64-byte 0/180 record, separate 90/270 probes and all cyclic galleries. No new validation objects.

Compare raw scores to subtracting the mean of 20 other candidates after excluding the candidate and its strongest rival, or the mean of the best four of those 20. Require all comparisons valid or abort. Verify top two and gap preservation. Reject tied leaders. Each arm uses a pair cutoff allowing floor(0.002 times calibration nonmates), then independently requires top plus half gap strictly above every unique unfamiliar calibration winner. Report first and rolling counts including raw standalone and contextual nonmates separately. A contextual pass alone cannot establish standalone verification. Expect reduced sensitivity to class-wide score shifts but possible rejection of close matches, particularly with few calibration panels. Evaluation is exploratory because these objects were previously examined.

## Results

[Thresholds and panel counts](gallery-center.csv). The initial calibration run stopped on an array indexing error. Adding the singleton gallery dimension fixed it without changing protocol. All top-two and gap checks passed. No wrong known object was accepted.

| Subtracted | First hits /264 | First unfamiliar /240 | First false pairs /10824 | Rolling hits /11088 | Rolling unfamiliar /10080 | Rolling false pairs /454608 |
|---|---:|---:|---:|---:|---:|---:|
| Nothing |230|0|57|9547|38|2398|
| Mean of 20 |190|0|15|7934|25|847|
| Mean of four |165|0|34|6957|14|1092|

Only the first row is standalone pair verification. Its rolling pooled result passed the point targets, with four unfamiliar objects responsible for the 38 accepts. But sofas reached only 1450/1848 correct with 1232/75768 false pairs, and tables reached 1558/1848 correct. Even though the true sofa led 1831 times, centering cut accepted hits to 136 and 125. Both adjustments hurt pooled recognition. Reject them. Repeated galleries share probes and the four models have different thresholds. This result does not supersede [independent validation](confidence_transfer.md).
