from setuptools import find_packages, setup


setup(
    name="oyster-meat-yield",
    version="0.1.0",
    description="Tabular oyster meat weight prediction",
    packages=find_packages(),
    install_requires=[
        "Flask>=3.1,<4",
        "joblib>=1.6,<2",
        "numpy>=2.0,<3",
        "pandas>=2.2,<4",
        "scikit-learn>=1.6,<2",
    ],
)
