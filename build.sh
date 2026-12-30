set -e
c++ -std=c++17 -fPIC -shared -O3 motor.cpp -o motor.so
