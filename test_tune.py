import sys; sys.path.insert(0,'.')
from controllers.fuzzy_controller import FuzzyController

def test_fuzzy_tune():
    flc = FuzzyController()
    
    # We want to check outputs for anticipation scenarios
    # 1. At safe distance (gap_error = 0), but closing fast (delta_error = -10)
    print("Gap=0, d=-10: ", flc.compute(0.0, -10.0))
    
    # 2. Slightly far (gap_error = 10), but closing fast (delta_error = -10)
    print("Gap=10, d=-10: ", flc.compute(10.0, -10.0))

if __name__ == '__main__':
    test_fuzzy_tune()
