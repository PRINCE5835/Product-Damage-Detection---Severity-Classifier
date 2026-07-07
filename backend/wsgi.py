import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from app import app

if __name__ == '__main__':
    app.run()
