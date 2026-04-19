import seaborn as sns
import matplotlib.pyplot as plt

def plot_performance(df):
    sns.countplot(x='performance', data=df)
    plt.title("Performance Distribution")
    plt.savefig("images/performance.png")
    plt.show()

def plot_confusion_matrix(cm):
    sns.heatmap(cm, annot=True)
    plt.title("Confusion Matrix")
    plt.savefig("images/confusion_matrix.png")
    plt.show()