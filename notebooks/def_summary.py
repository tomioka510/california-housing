import numpy as np 
import pandas as pd
from matplotlib import pyplot as plt





def add_features(X):

    X = X.copy()
    X["distance_from_LA"] = ((X["Latitude"] - 34.05)**2 + (X["Longitude"] - (-118.24))**2)**0.5
    X["distance_from_SF"] = ((X["Latitude"] - 37.77)**2 + (X["Longitude"] - (-122.42))**2)**0.5

   

    return X 



