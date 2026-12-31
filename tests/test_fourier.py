def test_fourier_differentation(show=False):
    """Test the differentation routine of FourierGrid"""
    import numpy as np
    from psecas import FourierGrid

    N = 256
    zmin = 0
    zmax = 2
    grid = FourierGrid(128, -20, 30)
    
    # Use the setter methods
    grid.zmin = zmin
    grid.zmax = zmax
    grid.N = N

    assert grid.zmin == zmin
    assert grid.zmax == zmax
    assert grid.N == N

    assert grid.zg[0] < grid.zg[-1]

    z = grid.zg
    y = np.tanh((z - 1.5) / 0.05) - np.tanh((z - 0.5) / 0.05) + 1.0
    yp_exac = (
        -np.tanh((z - 1.5) / 0.05) ** 2 / 0.05
        + np.tanh((z - 0.5) / 0.05) ** 2 / 0.05
    )
    yp_num = np.matmul(grid.d1, y)

    np.testing.assert_allclose(yp_num, grid.der(y), atol=1e-16)

    if show:
        import matplotlib.pyplot as plt

        plt.figure(1)
        plt.clf()
        plt.title("Differentation with matrix (FourierGrid)")
        plt.plot(z, yp_exac, "-")
        plt.plot(z, yp_num, "--")
        plt.show()

    np.testing.assert_allclose(yp_num, yp_exac, atol=1e-7)

    return (yp_num, yp_exac)


def test_fourier_constant_on_odd_grids():
    """A constant has zero first and second derivatives, even at the seam."""
    import numpy as np
    from psecas import FourierGrid

    for N in (1, 33):
        grid = FourierGrid(N, 0, 2 * np.pi)
        values = np.ones(N)
        np.testing.assert_allclose(grid.der(values), 0, atol=1e-12)
        np.testing.assert_allclose(grid.dder(values), 0, atol=1e-12)


def test_fourier_derivatives_on_odd_and_even_grids():
    """Differentiate a periodic mode on a domain of length other than 2 pi."""
    import numpy as np
    from psecas import FourierGrid

    for N in (16, 17):
        grid = FourierGrid(N, -1, 3)
        k = 6 * np.pi / grid.L
        phase = k * (grid.zg - grid.zmin)
        values = np.sin(phase)
        np.testing.assert_allclose(
            grid.der(values), k * np.cos(phase), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            grid.dder(values), -k ** 2 * values, rtol=0, atol=1e-12
        )


def test_fourier_interpolation(show=False):
    """Test the inperpolation routine of FourierGrid"""
    import numpy as np
    from psecas import FourierGrid

    N = 16
    zmin = 0
    zmax = np.pi * np.sqrt(2)
    grid = FourierGrid(N, zmin, zmax)

    grid_fine = FourierGrid(N * 4, zmin, zmax)
    z = grid_fine.zg

    # y = np.sin(5 * 2 * np.pi * grid.zg / grid.L)
    # y_fine = np.sin(5 * 2 * np.pi * z / grid.L)

    y = (
        np.sin(5 * 2 * np.pi * grid.zg / grid.L)
        * np.cos(2 * np.pi * grid.zg / grid.L) ** 2
    )
    y_fine = (
        np.sin(5 * 2 * np.pi * z / grid.L)
        * np.cos(2 * np.pi * z / grid.L) ** 2
    )

    y_interpolated = grid.interpolate(z, y)

    if show:
        import matplotlib.pyplot as plt
        plt.figure(1)
        plt.clf()
        plt.title("Interpolation with Fourier series")
        plt.plot(z, y_fine, "-")
        plt.plot(z, y_interpolated, "--")
        plt.plot(grid.zg, y, "+")
        plt.show()

    np.testing.assert_allclose(y_fine, y_interpolated, atol=1e-12)

    return (y_fine, y_interpolated)


if __name__ == "__main__":
    (yp_num, yp_exac) = test_fourier_differentation(show=True)
    (y_fine, y_interpolated) = test_fourier_interpolation(show=True)
