# J model comparison reflection

Features derive from order history available before the forecast month. Both batch inference and validation use the same fitted pipeline and raw input schema. I select by validation Brier loss and keep the earlier model if the boosted candidate provides no improvement.
