import sys
import time
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import skew
from sklearn import preprocessing, metrics
from sklearn import tree
from sklearn import utils
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, accuracy_score, classification_report, confusion_matrix, \
    mean_squared_error
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
import math
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import PCA
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from matplotlib.colors import ListedColormap
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier, RandomForestRegressor
import xgboost as xgb

print("data cleaning in progress")

# animation = ["10%", "20%", "30%", "40%", "50%", "60%", "70%", "80%", "90%", "100%"]
animation = ["[■□□□□□□□□□]", "[■■□□□□□□□□]", "[■■■□□□□□□□]", "[■■■■□□□□□□]", "[■■■■■□□□□□]", "[■■■■■■□□□□]",
             "[■■■■■■■□□□]", "[■■■■■■■■□□]", "[■■■■■■■■■□]", "[■■■■■■■■■■]"]

for i in range(len(animation)):
    time.sleep(0.5)
    sys.stdout.write("\r" + animation[i % len(animation)])
    sys.stdout.flush()

print("\ndata has been cleaned")

data = pd.read_csv("disney_plus_shows.csv")
data = data.drop(columns="writer")
data = data.drop(columns="awards")

data.columns = ['imdb_id', 'title',
                'plot', 'type',
                'rating', 'years',
                'release_year', 'date_added',
                'duration', 'genre',
                'director', 'cast', 'language', 'country',
                'meta_score', 'imdb_ratings', 'imdb_votes']

# Dimensionality Reduction

# Recursive Feature Elimination
data.duplicated().value_counts()
data.drop_duplicates(inplace=True)
data.duplicated().value_counts()

# Data Cleaning

# Missing value
data["director"] = data["director"].fillna("Unknown")
data["country"] = data["country"].fillna("Unknown")
data["plot"] = data["plot"].fillna("Unknown")
data["type"] = data["type"].fillna("Unknown")
data["genre"] = data["genre"].fillna("Unknown")
data["cast"] = data["cast"].fillna("Unknown")
data["language"] = data["language"].fillna("Unknown")
data["rating"] = data["rating"].fillna("Unknown")

data["duration"].replace("min", "", regex=True, inplace=True)
data["duration"].replace("1 h", "60", regex=True, inplace=True)
data.duration = pd.to_numeric(data.duration)
duration_median = data["duration"].median()
data["duration"] = data["duration"].fillna(duration_median)
data["duration"] = data["duration"].astype("int64")

meta_median = data["meta_score"].median()
data["meta_score"].fillna(meta_median, inplace=True)

imdb_ratings_median = data["imdb_ratings"].median()
data["imdb_ratings"].fillna(imdb_ratings_median, inplace=True)

data.imdb_votes = data.imdb_votes.str.replace(",", "")
data.imdb_votes = pd.to_numeric(data.imdb_votes)
imdb_votes_median = data["imdb_votes"].median()
data["imdb_votes"].fillna(imdb_votes_median, inplace=True)
data["imdb_votes"] = data["imdb_votes"].astype("int64")

# Feature Engineering

# Deal with date
data["release_year"] = pd.to_datetime(data["release_year"])
data["year"] = data["release_year"].dt.year
data["month"] = data["release_year"].dt.month
data["day"] = data["release_year"].dt.day

# Combining/Splitting Features
data = data.drop(columns="years")
data.dropna(subset=['imdb_id', 'title', 'release_year', 'year', 'month', 'day'], inplace=True)

data.sort_values('year')
data["rating status"] = data["imdb_ratings"].apply(lambda x: "rating high" if x >= 5.0 else "rating low")
data.sort_values('imdb_ratings', ascending=False)

data_new = data[['title', 'type', 'year', 'imdb_ratings']] \
    .groupby(['title', 'type', 'year']).mean().reset_index()
data_new.sort_values('imdb_ratings', ascending=False)

marvel_keywords = ['marvel', 'black widow', 'captain america', 'iron man', 'hawkeye', 'falcon', 'spider-man',
                   'avengers'
    , 'doctor strange', 'thor', 'black panther', 'agent carter', 'runaways', 'inhumans', 'rocket & groot'
    , 'x-men', 'shang-chi', 'ant-man', 'guardians of the galaxy', 'loki', 'wanda vision', 'fantastic four',
                   'hulk']
pattern = '|'.join(marvel_keywords)

data['marvel'] = data['title'].str.lower().str.contains(pattern)

data[['type', 'title', 'duration']].groupby(['title', 'type']).mean()
# DECISION TREE
datanew1 = data.copy()

# duration,metascore,imdb_ratings,imdb_votes,year
datanew1 = datanew1.drop(columns="imdb_id")
datanew1 = datanew1.drop(columns="title")
datanew1 = datanew1.drop(columns="plot")
datanew1 = datanew1.drop(columns="type")
datanew1 = datanew1.drop(columns="rating")
datanew1 = datanew1.drop(columns="release_year")
datanew1 = datanew1.drop(columns="date_added")
datanew1 = datanew1.drop(columns="genre")
datanew1 = datanew1.drop(columns="director")
datanew1 = datanew1.drop(columns="cast")
datanew1 = datanew1.drop(columns="language")
datanew1 = datanew1.drop(columns="country")
datanew1 = datanew1.drop(columns="rating status")
datanew1 = datanew1.drop(columns="month")
datanew1 = datanew1.drop(columns="day")
datanew1 = datanew1.drop(columns="marvel")
data['marvel'].value_counts()
marvel = data[data['marvel'] == True]

X, y = make_classification(n_samples=100000, n_features=2, n_informative=2,
                           n_redundant=0, n_repeated=0, n_classes=2,
                           n_clusters_per_class=1,
                           weights=[0.995, 0.005],
                           class_sep=0.5, random_state=0)
df = pd.DataFrame({'movie': X[:, 0], 'series': X[:, 1], 'type': y})

imdb_mean_of_marvel = marvel["imdb_ratings"].mean()
imdb_mean_of_All_Movies = data_new["imdb_ratings"].mean()
dataNew = data.copy()


def LABEL_ENCODING(c1):
    label_encoder = preprocessing.LabelEncoder()
    dataNew[c1] = label_encoder.fit_transform(dataNew[c1])
    dataNew[c1].unique()


LABEL_ENCODING("imdb_id")
LABEL_ENCODING("title")
LABEL_ENCODING("plot")
LABEL_ENCODING("type")
LABEL_ENCODING("rating")
LABEL_ENCODING("release_year")
LABEL_ENCODING("date_added")
LABEL_ENCODING("genre")
LABEL_ENCODING("director")
LABEL_ENCODING("cast")
LABEL_ENCODING("language")
LABEL_ENCODING("country")
LABEL_ENCODING("imdb_ratings")
LABEL_ENCODING("rating status")
LABEL_ENCODING("marvel")

dataNew["meta_score"] = dataNew["meta_score"].astype("int64")
dataNew["year"] = dataNew["year"].astype("int64")
dataNew["month"] = dataNew["month"].astype("int64")
dataNew["day"] = dataNew["day"].astype("int64")

scaler = StandardScaler()
scaler.fit(dataNew.drop('meta_score', axis=1))

scaled_features = scaler.transform(dataNew.drop('meta_score', axis=1))
dn_feat = pd.DataFrame(scaled_features, columns=dataNew.columns.drop('meta_score'))
X = dn_feat
y = dataNew['meta_score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=100)

while (True):
    print("1-Marvel\n2-Normalization\n3-Systematic Sampling\n4-Random Sampling\n5-Stratified Sampling"
          "\n6-Cluster Sampling\n7-Weighted Sampling\n8-Min-Max Normalization\n9-Imbalanced dataset"
          "\n10-Support vector machine\n11-PCA\n12-K-fold Cross Validation"
          "\n13-KNN\n14-EDA Part\n15-Skewness\n16-imdb mean of all movies\n17-K fold cross validation"
          "\n18-MSE\n19-DECISION TREE"
          "\n20-K-Means\n21-Logistic Regression\n22-Aggregation\n23-Ensemble Method\n24-Exit\n")
    cvp = int(input("Selection"))
    if (cvp == 1):
        print("Marvel Shows in Disney+")

        print(marvel.shape)
    elif (cvp == 2):
        # Normalization
        print("********************* Normalization *******************************")
        print("Normalize of imdb ratings")
        mi = np.array(data['imdb_ratings'])
        normalized_mi = preprocessing.normalize([mi])
        print(normalized_mi)

        print("Normalize of meta score")
        ms = np.array(data['meta_score'])
        normalized_ms = preprocessing.normalize([ms])
        print(normalized_ms)
        print("******************************************************************")
    elif (cvp == 3):

        # Systematic sampling
        print("********************* Systematic Sampling *******************************")
        sys_sample_d = data.iloc[::8]
        # print(sys_sample_d)
        imdb_mean_sys = sys_sample_d["imdb_ratings"].mean()
        print("Mean of systematic sample imdb ratings is: ")
        print(imdb_mean_sys)
        imdb_median_sys = sys_sample_d["imdb_ratings"].median()
        print("Median of systematic sample imdb ratings is: ")
        print(imdb_median_sys)
        meta_mean_sys = sys_sample_d["meta_score"].mean()
        print("Mean of systematic sample meta scores is: ")
        print(meta_mean_sys)
        meta_median_sys = sys_sample_d["meta_score"].median()
        print("Median of systematic sample meta scores is: ")
        print(meta_median_sys)
        print(sys_sample_d["type"].value_counts())
        print("******************************************************************")
    elif (cvp == 4):
        # Random Sampling
        print("********************* Random Sampling *******************************")
        rnd_sample_d = data.sample(100)
        # print(rnd_sample_d)
        imdb_mean_rnd = rnd_sample_d["imdb_ratings"].mean()
        print("\nMean of random sample imdb ratings is: ")
        print(imdb_mean_rnd)
        imdb_median_rnd = rnd_sample_d["imdb_ratings"].median()
        print("Median of random sample imdb ratings is: ")
        print(imdb_median_rnd)
        meta_mean_rnd = rnd_sample_d["meta_score"].mean()
        print("Mean of random sample meta scores is: ")
        print(meta_mean_rnd)
        meta_median_rnd = rnd_sample_d["meta_score"].median()
        print("Median of random sample meta scores is: ")
        print(meta_median_rnd)
        print(rnd_sample_d["type"].value_counts())
        print("******************************************************************")
    elif (cvp == 5):
        print("********************* Stratified Sampling *******************************")
        # Stratified Sampling
        str_sample_d = data.groupby('type', group_keys=False).apply(lambda x: x.sample(22))
        # print(str_sample_d)
        imdb_mean_str = str_sample_d["imdb_ratings"].mean()
        print("\nMean of stratified sample imdb ratings is: ")
        print(imdb_mean_str)
        imdb_median_str = str_sample_d["imdb_ratings"].median()
        print("Median of stratified sample imdb ratings is: ")
        print(imdb_median_str)
        meta_mean_str = str_sample_d["meta_score"].mean()
        print("Mean of stratified sample meta scores is: ")
        print(meta_mean_str)
        meta_median_str = str_sample_d["meta_score"].median()
        print("Median of stratified sample meta scores is: ")
        print(meta_median_str)
        print(str_sample_d["type"].value_counts())
        print("******************************************************************")
    elif (cvp == 6):
        print("********************* Cluster Sampling *******************************")
        # Cluster Sampling
        # randomly choose 10 years out of the all
        clusters = np.random.choice(np.arange(1980, 2020), size=10, replace=False)
        cltr_sample_d = data[data['year'].isin(clusters)]
        # print(cltr_sample_d)
        imdb_mean_cltr = cltr_sample_d["imdb_ratings"].mean()
        print("\nMean of clustered sample imdb ratings is: ")
        print(imdb_mean_cltr)
        imdb_median_cltr = cltr_sample_d["imdb_ratings"].median()
        print("Median of clustered sample imdb ratings is: ")
        print(imdb_median_cltr)
        meta_mean_cltr = cltr_sample_d["meta_score"].mean()
        print("Mean of clustered sample meta scores is: ")
        print(meta_mean_cltr)
        meta_median_cltr = cltr_sample_d["meta_score"].median()
        print("Median of clustered sample meta scores is: ")
        print(meta_median_cltr)
        print(cltr_sample_d["type"].value_counts())
        print("******************************************************************")
    elif (cvp == 7):
        print("********************* Weighted Sampling *******************************")
        # Weighted Sampling
        # In this case, content with higher year value will be more likely to be sampled than the other.
        wght_sample_d = data.sample(n=500, weights="year")
        # print(wght_sample_d)
        imdb_mean_wght = wght_sample_d["imdb_ratings"].mean()
        print("\nMean of weighted sample imdb ratings is: ")
        print(imdb_mean_wght)
        imdb_median_wght = wght_sample_d["imdb_ratings"].median()
        print("Median of weighted sample imdb ratings is: ")
        print(imdb_median_wght)
        meta_mean_wght = wght_sample_d["meta_score"].mean()
        print("Mean of weighted sample meta scores is: ")
        print(meta_mean_wght)
        meta_median_wght = wght_sample_d["meta_score"].median()
        print("Median of weighted sample meta scores is: ")
        print(meta_median_wght)
        print(wght_sample_d["type"].value_counts())
        print(wght_sample_d["year"].value_counts())
        print("******************************************************************")
    elif (cvp == 8):
        print("********************* Min-Max Normalization *******************************")
        # Min-max normalization
        minmaxn = marvel.iloc[:, [13, 14]]
        print("Min-max normalization  of Marvel imdb ratings and meta score")
        scaler = MinMaxScaler()
        model = scaler.fit(minmaxn)
        scaled_data = model.transform(minmaxn)
        print(scaled_data)

        fig, a = plt.subplots(1, 2)
        classes = np.random.randint(0, 10, 54)
        a[0].scatter(minmaxn['meta_score'], minmaxn['imdb_ratings'], c=classes)
        a[0].set_title("Original data")
        a[1].scatter(scaled_data[:, 0], scaled_data[:, 1], c=classes)
        a[1].set_title("MinMax scaled data")
        print(plt.show())
        print("******************************************************************")
    elif (cvp == 9):
        print("********************* Create an imbalanced dataset *******************************")
        # Create an imbalanced dataset

        # Check the target distribution
        df['type'].value_counts(normalize=True)
        plt.figure(figsize=(12, 8))
        sns.scatterplot(x='movie', y='series', hue='type', data=df)
        plt.show()
        print(data["type"].value_counts())
        print("******************************************************************")
    elif (cvp == 10):
        print("********************* SVM *******************************")
        dn_feat = pd.DataFrame(scaled_features, columns=dataNew.columns.drop('meta_score'))
        X = dn_feat
        y = dataNew['meta_score']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=100)

        svclassifier = SVC(kernel='linear')
        svclassifier.fit(X_train, y_train)
        y_pred = svclassifier.predict(X_test)

        print(confusion_matrix(y_test, y_pred))
        print(classification_report(y_test, y_pred, zero_division=1))
        print("******************************************************************")
    elif (cvp == 11):
        # PCA
        print("********************* PCA *******************************")
        # Create a PCA object with 2 components
        pca = PCA(n_components=2)
        # Select all the columns except for 'imdb_id' and 'title'
        X = data.iloc[:, 13:19]
        # Fit the PCA object to the data and transform the data
        X_pca = pca.fit_transform(X)
        # Create a scatter plot of the first and second principal components
        plt.scatter(X_pca[:, 0], X_pca[:, 1])
        plt.show()
        # Print the explained variance ratio of the first two components
        print("PCA")
        print(pca.explained_variance_ratio_)
        print("******************************************************************")
    elif (cvp == 12):
        # K-fold Cross Validation
        print("********************* K-fold Cross Validation *******************************")
        x_fold = data.iloc[:, 13:19]
        y_fold = data.imdb_ratings

        x_train_fold, x_test_fold, y_train_fold, y_test_fold = train_test_split(x_fold, y_fold, test_size=0.25,
                                                                                random_state=0)

        print(x_fold.shape)
        print(x_train_fold.shape)
        print(x_test_fold.shape)

        model = LinearRegression();
        model.fit(x_train_fold, y_train_fold)
        ypred = model.predict(x_test_fold)
        print(mean_absolute_error(y_test_fold, ypred))

        multireg = LinearRegression()
        lin_score = cross_val_score(multireg, x_fold, y_fold, cv=5, scoring='neg_mean_absolute_error')
        lin_score_n = -lin_score
        print(lin_score_n)
        print(np.mean(lin_score_n))
        print("******************************************************************")
    elif (cvp == 13):
        print("********************* KNN *******************************")
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train, y_train)
        pred = knn.predict(X_test)
        print(pred)
        print(confusion_matrix(y_test, pred))
        print(classification_report(y_test, pred, zero_division=1))

        error_rate = []
        for i in range(1, 40):
            knn = KNeighborsClassifier(n_neighbors=i)
            knn.fit(X_train, y_train)
            pred_i = knn.predict(X_test)
            error_rate.append(np.mean(pred_i != y_test))

        plt.figure(figsize=(10, 6))
        plt.plot(range(1, 40), error_rate, color='blue', linestyle='--', marker='o', markerfacecolor='red',
                 markersize=10)
        plt.title('Error Rate vs K')
        plt.xlabel('K')
        plt.ylabel('Error Rate')
        plt.show()

        knn_acc = metrics.accuracy_score(y_test, pred)
        print("Accuracy:", metrics.accuracy_score(y_test, pred))
        print("******************************************************************")
    elif (cvp == 14):
        # EDA PART
        print("********************* EDA Part *******************************")
        print(data.isnull().sum())
        print(data.info())
        print("******************************************************************")
    elif (cvp == 15):
        # Skewness
        print("********************* Skewness *******************************")
        sns.histplot(data=data, x='imdb_ratings', kde=True)
        print(plt.show())
        d = data.iloc[:, 14]
        print(skew(d, axis=0, bias=True))

        print('Disney+ Shows Added Month')
        data.month.value_counts()
        sns.countplot(y=data.month, palette='rainbow')
        plt.title('Disney+ Shows Added Month')
        plt.xlabel('Frequency')
        plt.ylabel('Month')
        plt.show()

        print("Duration")
        data.duration.describe()
        sns.histplot(data.duration, color="violet")
        plt.title('Duration')
        plt.show()
        sns.boxplot(data.duration, color="skyblue")
        plt.show()

        sns.set()
        average_rating = data[['year', 'imdb_ratings']]
        average_rating = data.groupby('year').agg({'imdb_ratings': 'mean'}).sort_values('imdb_ratings',
                                                                                        ascending=False).reset_index()
        fig = plt.figure(figsize=(20, 15))
        sns.barplot(x='year',
                    y='imdb_ratings',
                    data=average_rating,
                    errorbar=None)
        plt.ylabel("rating", size=20)
        plt.xlabel('years', size=20)
        plt.xticks(rotation=90)
        plt.title("Average rating of movies by year", size=30);
        plt.show()

        data2 = data[data["type"] == "movie"]
        data3 = data[data["type"] == "series"]
        print(data2.shape)
        print(data3.shape)

        data4 = resample(data2,
                         replace=True,
                         n_samples=len(data3),
                         random_state=42)

        print(data4.shape)

        data5 = pd.concat([data4, data3])

        print(data5["type"].value_counts())

        data5.groupby('type').size().plot(kind='pie',
                                          y="type",
                                          label="Type",
                                          autopct='%1.1f%%')
        plt.show()

        data['status'] = pd.cut(data['imdb_ratings'], bins=[1.0, 5.0, 7.5, 10.0], labels=['Poor', 'Bad', 'Good'])
        d = data.groupby(['type', 'status'])['type'].size().unstack()
        d.plot(kind='bar', stacked=True, title="tabel")
        plt.show()

        sns.countplot(y=marvel.rating)
        plt.title("Rating of Disney+'s Marvel Shows")
        plt.show()

        sns.countplot(y=marvel.imdb_ratings)
        plt.title("Imdb Rating of Disney+'s Marvel Shows")
        plt.show()

        plt.scatter(marvel["imdb_ratings"], marvel["release_year"])
        plt.title("Imdb rating of Disney+'s Marvel Shows")
        plt.show()

        print('Types of Marvel Shows')
        marvel.type.value_counts()
        sns.countplot(x=marvel.type, palette='rainbow')
        plt.title('Types of Marvel Shows')
        plt.xlabel('Type')
        plt.ylabel('Count')
        plt.show()
        print("******************************************************************")
    elif (cvp == 16):
        # imdb mean of all movies
        print("********************* imdb mean of all movies *******************************")
        print("Mean of all movies imdb ratings is: ")
        print(imdb_mean_of_All_Movies)
        print("******************************************************************")
        # imdb mean of marvel movies
        print("********************* imdb mean of marvel movies *******************************")
        print("Mean of marvel movies imdb ratings is: ")
        print(imdb_mean_of_marvel)
        # Create the bar chart
        print("********************* Create the bar chart *******************************")
        plt.bar(["Marvel", "All"], [imdb_mean_of_marvel, imdb_mean_of_All_Movies])
        print("******************************************************************")
        # Add a title and labels to the x- and y-axes
        print("********************* # Add a title and labels to the x- and y-axes *******************************")
        plt.title("Comparison of Marvel and All Movie IMDB Ratings")
        plt.xlabel("Movie Type")
        plt.ylabel("Average Rating")
        # Show the plot
        plt.bar("Marvel", imdb_mean_of_marvel, color='red')
        plt.show()
        print("******************************************************************")
    elif (cvp == 17):
        # K fold cross validation
        print("********************* # K fold cross validation *******************************")
        x = data.iloc[:, 13:19]
        y = data.imdb_ratings

        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)

        print(x.shape)
        print(x_train.shape)
        print(x_test.shape)

        model = LinearRegression()
        model.fit(x_train, y_train)
        ypred = model.predict(x_test)
        print("Mean absolute error is: ")
        print(mean_absolute_error(y_test, ypred))
        mse = mean_squared_error(y_test, ypred)
        print("Mean squared error is: ")
        print(mse)
        print("Root mean squared error is: ")
        print(math.sqrt(mse))
        print("******************************************************************")
    elif (cvp == 18):
        # MSE
        print("********************* MSE *******************************")
        # Plotting a line of best fit
        sns.regplot(data=data, x='imdb_ratings', y='meta_score', ci=None)
        plt.ylim(bottom=0)
        plt.xlim(left=0)
        print(plt.show())
        model = LinearRegression()
        model.fit(data[['imdb_ratings']], data['meta_score'])
        y_2 = model.predict(data[['imdb_ratings']])
        data['y_predicted'] = y_2
        print(data.head())
        print(plt.show())

        mse = mean_squared_error(data['meta_score'], data['y_predicted'])
        print(mse)
        print("******************************************************************")
    elif (cvp == 19):
        # DECISION TREE
        print("********************* DECISION TREE *******************************")
        features = ['duration', 'imdb_votes', 'imdb_ratings', 'year']

        X = datanew1[features]
        y = datanew1['meta_score']
        X = X.values
        y = y.values
        dtree = DecisionTreeClassifier()
        dtree = dtree.fit(X, y)

        tree.plot_tree(dtree, feature_names=features)
        print(datanew1.head(5))
        print("Predicted value of meta score is: ")
        print(dtree.predict([[97, 283945, 7.3, 1999.0]]))
        print(plt.show())
        print("******************************************************************")
    elif (cvp == 20):
        # K-Means
        print("********************* # k-means *******************************")
        data1 = dataNew.iloc[:, 13:16]

        scaling = StandardScaler()
        scaled = scaling.fit_transform(data1)
        scaled_df = pd.DataFrame(scaled, columns=data1.columns)

        a = []
        K = range(1, 10)
        for i in K:
            kmean = KMeans(n_clusters=i)
            kmean.fit(data1)
            a.append(kmean.inertia_)

        plt.plot(K, a, marker='o')
        plt.title('Elbow Method', fontsize=15)
        plt.xlabel('Number of clusters', fontsize=15)
        plt.ylabel('Sum of Squared distance', fontsize=15)
        plt.show()

        kmeans = KMeans(n_clusters=3, random_state=111)
        kmeans.fit(scaled_df)
        print(pd.Series(kmeans.labels_).value_counts())

        cluster_labels = kmeans.fit_predict(scaled_df)
        preds = kmeans.labels_
        kmeans_df = pd.DataFrame(dataNew)
        kmeans_df['KMeans_Clusters'] = preds
        print(kmeans_df.head(10))

        high_rating = kmeans_df[kmeans_df['KMeans_Clusters'] == 0]['imdb_ratings']
        rating = kmeans_df[kmeans_df['KMeans_Clusters'] == 1]['imdb_ratings']
        low_rating = kmeans_df[kmeans_df['KMeans_Clusters'] == 2]['imdb_ratings']

        print("Number of movies with high ratings", len(high_rating))
        print("Number of movies with ratings ", len(rating))
        print("Number of movies with low ratings", len(low_rating))

        print("******************************************************************")
    elif (cvp == 21):
        # Logistic Regression-1
        print("********************* Logistic Regression-1 *******************************")
        scaler = StandardScaler()
        scaler.fit(dataNew.drop('meta_score', axis=1))

        scaled_features = scaler.transform(dataNew.drop('meta_score', axis=1))
        dn_feat = pd.DataFrame(scaled_features, columns=dataNew.columns.drop('meta_score'))
        X_log = dn_feat
        y_log = dataNew['meta_score']
        X_train_log, X_test_log, y_train_log, y_test_log = train_test_split(X_log, y_log, test_size=0.2,
                                                                            random_state=100)

        logmodel = LogisticRegression(max_iter=1000)
        logmodel.fit(X_train_log, y_train_log)
        pred = logmodel.predict(X_test_log)

        print(confusion_matrix(y_test_log, pred))
        print(classification_report(y_test_log, pred, zero_division=1))

        log_reg_acc = logmodel.score(X_test_log, y_test_log)
        print('Accuracy:', log_reg_acc)
        print("******************************************************************")
    elif (cvp == 22):
        print("********************* Aggregation *******************************")
        # Aggregation
        # applied multiple aggregation functions to the type column by passing a list of functions to compute both the mean and standard deviation of the "imdb_ratings" column
        rating_stats = marvel.groupby('type')['imdb_ratings'].agg(['mean', 'std'])
        print("Mean and standard deviation according to the type of Marvel Data");
        print(rating_stats.head())
        print("******************************************************************")
    elif (cvp == 23):
        print("********************* Ensemble Method ****************************")
        x = data.iloc[:, 13:19]
        y = data["imdb_ratings"]
        # Splitting between train data into training and validation dataset
        X_train, X_test, y_train, y_test = train_test_split(
            x, y, test_size=0.20)
        # initializing all the model objects with default parameters
        model_1 = LinearRegression()
        model_2 = xgb.XGBRegressor()
        model_3 = RandomForestRegressor()
        # training all the model on the training dataset
        model_1.fit(X_train, y_train)
        model_2.fit(X_train, y_train)
        model_3.fit(X_train, y_train)
        # predicting the output on the validation dataset
        pred_1 = model_1.predict(X_test)
        pred_2 = model_2.predict(X_test)
        pred_3 = model_3.predict(X_test)
        # final prediction after averaging on the prediction of all 3 models
        pred_final = (pred_1 + pred_2 + pred_3) / 3.0
        print(pred_final)
        # printing the mean squared error between real value and predicted value
        print("\nMean squared error between real value and predicted value:")
        print(mean_squared_error(y_test, pred_final))

    elif (cvp == 24):
        print("Exit")
        break
