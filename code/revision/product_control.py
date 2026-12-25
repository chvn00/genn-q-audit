"""Test of the explanation in Section 5.7: why the entangled block helps on NARMA10 and Lorenz.
Arms (same search, partitions and budget as forecast.py; 30 seeds): entangled2 (G=2), prodtanh3 (blocks of three, product of tanh terms: product form, not periodic),
sumcos3 (blocks of three, mean of cosine terms: periodic, not a product). Usage: python product_control.py <activation> <seed> <out.json>"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forecast
if __name__ == "__main__":
    json.dump(forecast.run(sys.argv[1], int(sys.argv[2])), open(sys.argv[3], "w"))
