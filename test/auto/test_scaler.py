import numpy as np
import unittest

from mmm.data.serializable_scaler import SerializableScaler


class SerializableScalerTest(unittest.TestCase):
    def test_serializable_scaler_to_dict(self):
        scaler = SerializableScaler()
        data = np.array([1, 2, 3, 4])
        scaler.fit(data)

        self.assertDictEqual(scaler.to_dict(), {"divide_by": 2.5, "multiply_by": 1.0})

    def test_serializable_scaler_from_dict(self):
        scaler = SerializableScaler()
        scaler.from_dict(
            {
                "multiply_by": [2, 1],
                "divide_by": [1, 2],
            }
        )

        data = np.ones(2)
        transformed = scaler.transform(data)
        expected = np.array([2, 0.5])

        np.testing.assert_array_equal(transformed, expected)

    def test_serializable_scaler_values_that_cancel_out(self):
        # one column per feature: sums to zero, all negative, non-negative with a zero, all zero
        data = np.array(
            [
                [-2.0, -1.0, 0.0, 0.0],
                [2.0, -3.0, 2.0, 0.0],
                [-1.0, -2.0, 4.0, 0.0],
                [1.0, -2.0, 6.0, 0.0],
            ]
        )

        scaler = SerializableScaler()
        scaled = scaler.fit_transform(data)

        np.testing.assert_allclose(scaler.divide_by, [1.5, 2.0, 4.0, 1.0])
        np.testing.assert_allclose(scaled[:, 0], [-2 / 1.5, 2 / 1.5, -1 / 1.5, 1 / 1.5], rtol=1e-6)
