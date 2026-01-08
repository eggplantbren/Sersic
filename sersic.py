import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gamma

class Sersic:
    def __init__(self, params):
        """
        Initialise from a list/vector of parameters.
        In order, these are M, Re, n,  q, xc, yc, theta.
        """
        self.M, self.Re, self.n, self.q, self.xc, self.yc, self.theta = params
        self.cos_theta = np.cos(self.theta)
        self.sin_theta = np.sin(self.theta)
        self.bn = 2*self.n - 1/3 + 4/405/self.n + 46/25515/self.n**2 \
                + 131/1148175/self.n**3 - 2194697/30690717750/self.n**4
        self.Ie = self.M*self.bn**(2*self.n) \
                    /(2*np.pi*self.Re**2 \
                        *self.n*gamma(2*self.n)* np.exp(self.bn))

        assert self.n > 0.36 and self.n < 10.0

    def evaluate(self, x, y):
        """
        Evaluate the Sersic profile at the given position(s).
        """
        xx =  (x - self.xc)*self.cos_theta + (y - self.yc)*self.sin_theta
        yy = -(x - self.xc)*self.sin_theta + (y - self.yc)*self.cos_theta
        rsq = self.q*xx**2 + yy**2/self.q
        
        f = self.Ie*np.exp(-self.bn*((rsq/self.Re**2)**(0.5/self.n) - 1.0))
        return f



if __name__ == "__main__":

    x = np.linspace(-5.0, 5.0, 1001)
    h = x[1] - x[0]
    x, y = np.meshgrid(x, x)
    sersic = Sersic([1.0, 1.0, 0.6, 0.8, 0.0, 0.0, 1.0])
    f = sersic.evaluate(x, y)
    print(np.sum(f*h**2))

    plt.imshow(f, origin="lower")
    plt.show()
