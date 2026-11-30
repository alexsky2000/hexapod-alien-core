import sys
import os

# Add the project root to the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'tests')))

import unittest
import importlib

# Import the test module
test_module = importlib.import_module('test_autonomous_loop')

# Run the tests
loader = unittest.TestLoader()
suite = loader.loadTestsFromModule(test_module)
runner = unittest.TextTestRunner(verbosity=2)
result = runner.run(suite)

# Exit with error code if any failures
sys.exit(0 if result.wasSuccessful() else 1)