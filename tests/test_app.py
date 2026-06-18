from app import add

def test_add_pass():
    assert add(2, 3) == 5

def test_add_fail():
    # intentional failure for the demo
    assert add(2, 2) == 5