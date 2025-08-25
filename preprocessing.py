from data_loader import load

def prep(ticker, start, end): # main pipeline: load, clean, generate features and split data
    x = load(ticker, start, end)
    x = clean(x)         
    x = rol_vol(x)       
    x = ewm(x)     
    x = rsi(x)       
    x = clean_v2(x)     
    train, test = split(x)  
    return train, test


def clean(df): # drop unused columns, add target and returns columns
    df.drop(['High', 'Low', 'Open','Volume'], axis=1, inplace=True)
    df['target'] = df['Close'].shift(-1)
    df['returns'] = df['Close'].pct_change()
    return df

def rol_vol(df): #calculate 14 day rolling volatility
    df['rol_vol'] = df['returns'].rolling(window=14).std()
    return df

def ewm(df): # calculate exponential weighted moving average of close price
    df['ewm'] = df['Close'].ewm(alpha=0.6, adjust=False).mean()
    return df

def rsi(df): # calculate the 14 day relative strength index
    delta = df['Close'].diff()

    # Separate gains and losses
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Calculate exponential weighted means of gains and losses
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    df['rsi'] = rsi
    return df

def clean_v2(df): # remove first 14 rows due to rsi and rolling windows
    df = df.iloc[14:].reset_index()
    return df

def split(df, tsize=.7): # split data into a train and test set with a 70/30 split
    n = int(len(df) * tsize)
    train = df.iloc[:n].copy()
    test = df.iloc[n:].copy()
    train['set'] = 'train'
    test['set'] = 'test'
    return train, test

