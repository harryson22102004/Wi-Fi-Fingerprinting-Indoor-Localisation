from .localizer import FingerprintLocalizer, mean_localisation_error

def main():
    train = [[-42, -61, -75], [-55, -48, -70], [-68, -58, -43],
             [-45, -63, -73], [-57, -50, -69], [-66, -60, -45]]
    locations = [(0, 0), (1, 0), (2, 0), (0, 0), (1, 0), (2, 0)]
    model = FingerprintLocalizer(k=3).fit(train, locations)
    queries = [[-44, -62, -74], [-56, -49, -71], [-67, -59, -44]]
    predictions = model.predict(queries)
    print("Predicted grid locations:", predictions)
    print("Mean error (grid units):", round(mean_localisation_error(predictions, locations[:3]), 3))

if __name__ == "__main__":
    main()
