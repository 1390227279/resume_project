import unittest

from loss_monitor import analyze_loss_history


class LossMonitorTests(unittest.TestCase):
    def test_empty_history(self):
        self.assertEqual(analyze_loss_history([])["status"], "not_available")

    def test_improving_validation(self):
        result = analyze_loss_history([
            {"epoch": 1, "train_loss": 0.7, "validation_loss": 0.8},
            {"epoch": 2, "train_loss": 0.5, "validation_loss": 0.6},
            {"epoch": 3, "train_loss": 0.4, "validation_loss": 0.5},
        ])
        self.assertEqual(result["best_epoch"], 3)
        self.assertFalse(result["overfit_warning"])

    def test_train_down_validation_up_flags_overfit(self):
        result = analyze_loss_history([
            {"epoch": 1, "train_loss": 0.7, "validation_loss": 0.6},
            {"epoch": 2, "train_loss": 0.5, "validation_loss": 0.65},
            {"epoch": 3, "train_loss": 0.4, "validation_loss": 0.72},
        ], patience=2)
        self.assertEqual(result["best_epoch"], 1)
        self.assertTrue(result["overfit_warning"])
        self.assertEqual(result["recommendation"], "prefer_best_validation_checkpoint")

    def test_validation_plateau_without_train_improvement(self):
        result = analyze_loss_history([
            {"epoch": 1, "train_loss": 0.5, "validation_loss": 0.6},
            {"epoch": 2, "train_loss": 0.51, "validation_loss": 0.61},
            {"epoch": 3, "train_loss": 0.52, "validation_loss": 0.62},
        ], patience=2)
        self.assertFalse(result["overfit_warning"])
        self.assertEqual(
            result["recommendation"],
            "validation_plateau_review_learning_rate_or_stop",
        )


if __name__ == "__main__":
    unittest.main()
