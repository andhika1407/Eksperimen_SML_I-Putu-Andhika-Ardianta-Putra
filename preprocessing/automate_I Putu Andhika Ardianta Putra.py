from sklearn.preprocessing import MinMaxScaler, StandardScaler
import tensorflow as tf
 
def windowed_dataset(series, window_size, batch_size, shuffle_buffer=False):
    series = tf.expand_dims(series, axis=-1)
    ds = tf.data.Dataset.from_tensor_slices(series)
    ds = ds.window(window_size + 1, shift=1, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(window_size + 1))

    if(shuffle_buffer):
        ds = ds.shuffle(shuffle_buffer)
    
    ds = ds.map(lambda w: (w[:-1], w[-1:]))
    
    return ds.batch(batch_size).prefetch(1)

def preprocess_data(data, target_column, normalize=False, standardize=False, train_size=0.8, window_size=30, batch_size=16, shuffle_buffer=100):
    data.dropna(inplace=True)

    data.drop_duplicates(inplace=True)

    normalized_data = data.copy()

    scaler = None
    if(normalize):
        scaler = MinMaxScaler()
        normalized_data[target_column] = scaler.fit_transform(data[[target_column]])

    elif(standardize):
        scaler = StandardScaler()
        normalized_data[target_column] = scaler.fit_transform(data[[target_column]])


    split_time = int(len(normalized_data) * train_size)
    x_train = normalized_data[:split_time]
    x_valid = normalized_data[split_time:]

    train_set = windowed_dataset(x_train[target_column], window_size, batch_size, shuffle_buffer)
    test_set = windowed_dataset(x_valid[target_column], window_size, batch_size)

    return train_set, test_set, scaler