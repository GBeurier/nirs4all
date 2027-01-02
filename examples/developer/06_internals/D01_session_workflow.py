"""
D01 - Session Workflow: Managing Pipeline Sessions
===================================================

nirs4all.Session provides stateful session management for
complex workflows, model persistence, and iterative development.

This tutorial covers:

* Session creation
* Session methods: run, predict, retrain
* Session persistence (save/load)
* Session introspection
* Multi-session workflows

Prerequisites
-------------
- 01_quickstart/U02_basic_regression for pipeline basics

Next Steps
----------
See D04_parallel_branches to run several branches at the same time.

Duration: ~5 minutes
Difficulty: ★★★★☆
"""

# Standard library imports
import argparse
from pathlib import Path

from n4m import roles

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# NIRS4All imports
import nirs4all

# Parse command-line arguments
parser = argparse.ArgumentParser(description='D01 Session Workflow Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Introduction
# =============================================================================
print("\n" + "=" * 60)
print("D01 - Session Workflow: Managing Pipeline Sessions")
print("=" * 60)

print("""
nirs4all provides two main APIs:

1. Functional API (stateless):
    result = nirs4all.run(pipeline, dataset)

2. Session API (stateful):
    session = nirs4all.Session(pipeline=pipeline, name="MyModel")
    result = session.run(dataset)
    predictions = session.predict(new_data)
    session.save("model.n4a")

Session API is useful for:
  - Model persistence
  - Iterative development
  - Prediction on new data
  - Complex workflows
""")

# =============================================================================
# Section 1: Creating a Session
# =============================================================================
print("\n" + "-" * 60)
print("Example 1: Creating a Session")
print("-" * 60)

print("""
Create a session from a pipeline:

    session = nirs4all.Session(
        pipeline=pipeline,
        name="MyModel",
        verbose=1
    )
""")


session = nirs4all.Session(
    pipeline=[
        ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
        roles.SNV(),
        MinMaxScaler(),
        {"y_processing": StandardScaler()},
        PLSRegression(n_components=10),
    ],
    name="SessionDemo",
    verbose=1
)

print(f"\nSession created: {session.name}")
print(f"  Pipeline steps: {len(session.pipeline) if session.pipeline else 0}")
print(f"  Is trained: {session.is_trained}")

# =============================================================================
# Section 2: Running a Session
# =============================================================================
print("\n" + "-" * 60)
print("Example 2: Running a Session")
print("-" * 60)

print("""
Run the session to train the pipeline:

    result = session.run(dataset)
""")

result = session.run(
    dataset="sample_data/regression.yaml",
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print("\nSession run complete")
print(f"  Is trained: {session.is_trained}")
print(f"  Models: {len(result.models)}")
print(f"  Test RMSE: {result.best.score('test.rmse'):.4f}")

# =============================================================================
# Section 3: Making Predictions
# =============================================================================
print("\n" + "-" * 60)
print("Example 3: Making Predictions")
print("-" * 60)

print("""
Use trained session for predictions:

    predictions = session.predict(new_data)

The session applies all trained preprocessing steps
before passing data to the model.
""")

# Predict on new data (using same dataset for demo)
predictions = session.predict("sample_data/regression.yaml")

print("\nPredictions on new data:")
print(f"  Number of predictions: {len(predictions)}")
print(f"  First 3: {predictions.predicted[:3]}")

# =============================================================================
# Section 4: Session Introspection
# =============================================================================
print("\n" + "-" * 60)
print("Example 4: Session Introspection")
print("-" * 60)

print("""
Inspect session state:

    session.pipeline      # Pipeline definition
    session.is_trained    # Whether training completed
    session.model         # The trained model
""")

print("\nSession introspection:")
print(f"  Name: {session.name}")
print(f"  Pipeline steps: {len(session.pipeline) if session.pipeline else 0}")
print(f"  Is trained: {session.is_trained}")
print(f"  Model: {type(session.model).__name__}")

# =============================================================================
# Section 5: Saving a Session
# =============================================================================
print("\n" + "-" * 60)
print("Example 5: Saving a Session")
print("-" * 60)

print("""
Save session for later use:

    session.save("models/my_model.n4a")

Saves:
  - Pipeline definition
  - Trained step states
  - Configuration
  - Metadata
""")

save_path = Path("workspace/sessions/demo_session.n4a")
save_path.parent.mkdir(parents=True, exist_ok=True)

session.save(str(save_path))
print(f"\nSession saved to: {save_path}")
print(f"  File size: {save_path.stat().st_size / 1024:.1f} KB")

# =============================================================================
# Section 6: Loading a Session
# =============================================================================
print("\n" + "-" * 60)
print("Example 6: Loading a Session")
print("-" * 60)

print("""
Load a saved session:

    session = nirs4all.load_session("models/my_model.n4a")
    predictions = session.predict(new_data)
""")

loaded_session = nirs4all.load_session(str(save_path))

print(f"\nSession loaded: {loaded_session.name}")
print(f"  Is trained: {loaded_session.is_trained}")

# =============================================================================
# Section 7: Session Retraining
# =============================================================================
print("\n" + "-" * 60)
print("Example 7: Session Retraining")
print("-" * 60)

print("""
Retrain a session on new data:

    result = session.retrain(new_dataset)

With mode="transfer", the fitted preprocessing stays and only the model learns again.
""")

retrain_result = session.retrain("sample_data/regression.yaml")

print("\nSession retrained:")
print(f"  Models: {len(retrain_result.models)}")
print(f"  Test RMSE: {retrain_result.best.score('test.rmse'):.4f}")

# =============================================================================
# Section 8: Context Manager Usage
# =============================================================================
print("\n" + "-" * 60)
print("Example 8: Options Shared by Several Runs")
print("-" * 60)

print("""
A session without a pipeline gives its options to several runs:

    with nirs4all.session(verbose=1, save_artifacts=True) as s:
        r1 = nirs4all.run(pipeline1, data, session=s)
        r2 = nirs4all.run(pipeline2, data, session=s)
        # Both runs use the options of the session
""")

with nirs4all.session(verbose=0, save_artifacts=False) as s:
    # The runs share the options of the session
    r1 = nirs4all.run(
        pipeline=[MinMaxScaler(), ShuffleSplit(n_splits=2, random_state=42),
                  PLSRegression(n_components=5)],
        dataset="sample_data/regression.yaml",
        session=s
    )
    r2 = nirs4all.run(
        pipeline=[MinMaxScaler(), ShuffleSplit(n_splits=2, random_state=42),
                  PLSRegression(n_components=10)],
        dataset="sample_data/regression.yaml",
        session=s
    )
    print("\nContext manager comparison:")
    print(f"  PLS(5):  RMSE = {r1.best.score('test.rmse'):.4f}")
    print(f"  PLS(10): RMSE = {r2.best.score('test.rmse'):.4f}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
What we learned:
1. nirs4all.Session() keeps a pipeline and its trained model
2. session.run() trains the pipeline
3. session.predict() makes predictions
4. session.save()/load_session() for persistence
5. session.retrain() for model updates
6. A session gives its options to several runs

Key methods:
    session = nirs4all.Session(pipeline=..., name="...")
    result = session.run(dataset)
    predictions = session.predict(new_data)
    session.save("model.n4a")
    session = nirs4all.load_session("model.n4a")
    session.retrain(new_data)

Session vs Functional API:
- Use Session for: persistence, iterative work, production
- Use run() for: quick experiments, one-off analysis

Next: D04_parallel_branches.py - Several branches at the same time
""")

if args.show:
    import matplotlib.pyplot as plt
    plt.show()
