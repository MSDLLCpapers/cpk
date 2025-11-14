from setuptools import setup, find_packages

description = 'Compartmental PK (CPK) prediction'
long_description = 'Predicts compartmental PK curves and parameters based on sample times and concentrations'

classifiers = [
    'Development Status :: 4 - Beta',
    'Intended Audience :: Science/Research',
    'Topic :: Scientific/Engineering :: Bio-Informatics',
    'Topic :: Scientific/Engineering :: Medical Science Apps.',
    'Operating System :: Microsoft :: Windows',
    'Operating System :: POSIX :: Linux',
    'Operating System :: MacOS',
    'License :: OSI Approved :: MIT License',
    'Programming Language :: Python :: 3'
]

setup(
    name='auto-cpk',
    packages=find_packages(),
    version="1.0.0",
    description=description,
    author='MSD',
    license='MIT',
    classifiers=classifiers,
    install_requires=['pandas', 'numpy', 'lmfit'],
    entry_points={
        'console_scripts': [
            'cpk=cpk.run:main',
        ],
    },
)
