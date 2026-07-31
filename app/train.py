import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # فقط خطاهای خیلی مهم
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" # اختیاری، برای حذف پیام oneDNN
import joblib

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from keras.models import Sequential
from keras.layers import Dense,Input
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


#input_dim = 3
model=Sequential()
model.add(Input(shape=(3,)))   # دقت کن: (3,) با کاما
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(loss="mean_squared_error",optimizer='adam',metrics=["mean_squared_error"])
model.summary()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
dataset_path = os.path.join(PROJECT_DIR, 'data', 'co2.csv')

try:
    df = pd.read_csv(dataset_path)
    #print('Success')
    print(df.head())
except:
    print('fail')

x=df.drop('out1', axis=1)
y= df.out1
X_train,X_test,y_train,y_test=train_test_split(x, y, test_size=0.2)
scaler_x = StandardScaler()
scaler_y = StandardScaler()
y_train_reshaped = y_train.values.reshape(-1, 1)
y_test_reshaped = y_test.values.reshape(-1, 1)

x_train_scaled = scaler_x.fit_transform(X_train)
x_test_scaled = scaler_x.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train_reshaped)
y_test_scaled = scaler_y.transform(y_test_reshaped)
h=model.fit(x_train_scaled,y_train_scaled,epochs=790)

#----- for programming

y_p_scaled=model.predict(x_test_scaled )
y_p = scaler_y.inverse_transform(y_p_scaled)
print('y_test=',y_test)
print('y_p=',y_p)

model.save("co2_model.keras")
joblib.dump(scaler_x, "scaler_x.pkl")
joblib.dump(scaler_y, "scaler_y.pkl")

from sklearn.metrics import mean_absolute_error, r2_score

comparison = pd.DataFrame({
    "y_test": y_test.reset_index(drop=True),
    "y_pred": y_p.flatten()
})

print(comparison.head(10))
print("MAE =", mean_absolute_error(comparison["y_test"], comparison["y_pred"]))
print("R2  =", r2_score(comparison["y_test"], comparison["y_pred"]))



from matplotlib import pyplot as plt
er=h.history['loss']
er=er[15:]
print(h.history['loss'])
plt.plot(er)
plt.show()
