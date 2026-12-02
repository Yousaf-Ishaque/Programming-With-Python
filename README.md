# Programming with Python – DLMDSPWP01

## 1. Project Overview

This project was developed as part of final assignment of the Module DLMDSPWP01 – Programming with Python course at IU International University of Applied Sciences.

The objective is to develop a Python-based application that selects four ideal mathematical functions from a set of 50 candidates using the Least Squares Method. The application subsequently maps test observations to the selected ideal functions according to the maximum deviation criterion specified in the assignment.

The project uses object-oriented programming, SQLite database management, data processing with Pandas, data visualisation with Bokeh, and automated unit testing.

## 2. Project Objectives

The main objectives are:

(i) Load and process four training datasets, one test dataset, and 50 ideal functions.
(ii) Select the four best-fitting ideal functions using the Sum of Squared Errors (SSE).
(iii) Map test observations to the selected ideal functions using the √2 deviation criterion.
(iv) Store training, ideal, and mapped test data in an SQLite database.
(v) Visualise the datasets and mapping results using Bokeh.
(vi) Implement object-oriented programming, inheritance, and exception handling.
(vii) Validate the application using unit tests.

## 3. Technologies and Libraries

(i) Python
(ii) Pandas
(iii) NumPy
(iv) SQLAlchemy
(v) SQLite
(vi) Bokeh
(vii) Matplotlib
(viii) SciPy
(ix) Unittest

## 4. Selected Ideal Functions

The application selects the following ideal functions based on the minimum SSE:

| Training Function | Selected Ideal Function |
|---|---|
| y1 | y13 |
| y2 | y24 |
| y3 | y36 |
| y4 | y40 |

## 5. Test Data Mapping Results

The test dataset contains 100 observations.

| Mapping Result | Observations |
|---|---:|
| Successfully mapped | 34 |
| Unmapped | 66 |
| Total observations | 100 |

Test observations are mapped when their absolute deviation from a selected ideal function does not exceed the maximum training deviation multiplied by √2.

## 6. Database Structure

The application automatically creates an SQLite database named `assignment.db` using SQLAlchemy.

The database contains the following three tables:

- `training_data`: Stores the four training functions and their corresponding x-values.
- `ideal_data`: Stores all 50 ideal functions and their corresponding x-values.
- `test_data`: Stores the test observations, their mapping results, selected ideal functions, and corresponding deviations.

The database is populated automatically when the application is executed.

## 7. Data Visualisation

Bokeh is used to generate interactive visualisations of the training functions, selected ideal functions, test observations, and mapping results.

The visualisation output is generated as an HTML file.

## 8. Unit Testing

The project includes automated unit tests covering the main application components, including:

(i) Database operations
(ii) Data loading and validation
(iii) Ideal function selection
(iv) Test data mapping
(v) Boundary conditions
(vi) Exception handling

The recorded final test execution completed successfully with 43 tests passing.

## 9. Running the Project

(i) Clone the repository:

   `git clone <repository-url>`

(ii) Navigate to the project directory:

   `cd Programming-With-Python`

(iii) Install the required dependencies:

   `pip install -r requirements.txt`

(iv) Execute the main application:

   `python main.py`

(v) Run the unit tests:

   `python -m unittest discover`

(vi) Open the generated `visualizer.html` file in a web browser to view the visualisations.

## 10. Version Control

The project uses Git for version control.

The `main` branch contains the primary project version, while the `develop` branch serves as the integration branch for development activities.

Feature development is carried out using separate feature branches. Changes are committed, pushed to GitHub, submitted through Pull Requests, reviewed, and merged into the `develop` branch.

## 11. Academic Context

Course: DLMDSPWP01 – Programming with Python

University: IU International University of Applied Sciences

Instructor Name: Prof Rami Alkubaty

Project Type: Written Assignment
