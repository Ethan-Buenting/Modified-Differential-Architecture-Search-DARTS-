# CPRE 5870 Final Project: Neural Architecture Search

This project implements a Neural Architecture Search (NAS) system to automatically discover optimal Convolutional Neural Network architectures for datasets like STL-10 and Tiny ImageNet. It includes a Python-based search and training pipeline, as well as a C++ implementation for inference. As the current project stands, the Python implementation works as expected. The C++ for the STL-10 Model has not been implemented. For the TinyImageNet model the C++ implementation runs, but validation accuracy is not what is exepcted.

## Project Structure

The project is organized into two main directories:

*   **`Python/`**: Contains the core logic for the Neural Architecture Search.
    *   `model_train.ipynb`: The main Jupyter Notebook for running the architecture search and training the final model.
    *   `data/`: Stores the datasets (STL-10, Tiny ImageNet).
    *   `best_architecture_*.txt`: Output files containing the discovered optimal architectures.
    *   `best_model_*.pth`: Saved PyTorch model weights after training.

*   **`C++/`**: Contains a C++ implementation of neural network layers.
    *   `src/`: Source code for Convolutional and Dense layers.
    *   `Makefile`: Build script for compiling the C++ project.

## Python Environment Setup

To run the architecture search and training, you need to set up a Python environment.

### 1. Create a Virtual Environment (Recommended)
It is best practice to use a virtual environment to manage dependencies.

```bash
python3 -m venv .venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

### 2. Install Dependencies
The project dependencies are listed in `requirements.txt`. Install them using pip:

```bash
pip install -r requirements.txt
```

### 3. Running the Project
The primary entry point is the Jupyter Notebook.

1.  Navigate to the `Python/` directory.
2.  Open `model_train.ipynb` in VS Code or Jupyter Lab.
3.  At the top of the notebook there is a database option. Select the Database you want to generate the model for.
4.  Run the cells to execute the architecture search (Phase 1) and final model training (Phase 2).


## C++


## C++ Environment Setup

The C++ part of the project demonstrates the underlying operations of the neural network layers.

### 1. Prerequisites
C++ compiler installed (e.g., `g++`).

### 2. Compilation
Navigate to the `C++/` directory and use `make` to build the project.

```bash
cd C++
make
```

This will compile the source code and generate an executable in the `build/` directory.

### 3. Running the Executable
After compilation, you can run the program using:

```bash
./build/ml
```

To clean the build artifacts, you can run:

```bash
make clean
```
