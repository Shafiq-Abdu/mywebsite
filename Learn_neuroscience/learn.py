import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import statsmodels.api as sm

1+1
print(1+1)
x = np.array([1, 2, 3, 4, 5])
y = stats.poisson.rvs(size=100 , mu = 3)

df = pd.DataFrame({'x': x, 'y': [3,4,5,6,7]})
print(df)