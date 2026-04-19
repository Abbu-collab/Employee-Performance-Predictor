import pandas as pd
import numpy as np

def generate_data(n=500):
    np.random.seed(42)

    data = pd.DataFrame({
        'age': np.random.randint(22, 60, n),
        'experience': np.random.randint(1, 20, n),
        'salary': np.random.randint(20000, 100000, n),
        'department': np.random.choice(['HR', 'IT', 'Sales'], n),
        'training_hours': np.random.randint(10, 100, n)
    })

    # Performance logic
    data['performance'] = np.where(
        (data['experience'] > 10) & (data['training_hours'] > 50),
        'High',
        np.where(data['experience'] > 5, 'Medium', 'Low')
    )

    data.to_csv("data/employee_data.csv", index=False)
    print("Dataset created!")

    return data