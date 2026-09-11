import numpy as np

from astro_lora_risk.forecasting import kernel_gp_predict, kernel_pca


def test_kernel_gp_shapes_and_training_fit():
    x = np.linspace(0, 1, 8)[:, None]
    kernel = np.exp(-((x - x.T) ** 2) / 0.1)
    y = np.column_stack([x[:, 0], x[:, 0] ** 2])
    train, test = np.arange(6), np.arange(6, 8)
    prediction, sigma = kernel_gp_predict(kernel, train, test, y, 1e-3)
    assert prediction.shape == sigma.shape == (2, 2)
    assert np.all(sigma > 0)


def test_kernel_pca_centered_coordinates():
    kernel = np.eye(5)
    coordinates, values = kernel_pca(kernel)
    assert coordinates.shape == (5, 2)
    assert values.shape == (2,)
    assert np.allclose(coordinates.mean(0), 0, atol=1e-8)
