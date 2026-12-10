package screening;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * TR-1 through TR-4 tests for {@link DecisionTree#gini(List)},
 * {@link TrainingDataset#bootstrapSample(int)}, training-data replacements and similar cases.
 */
public class TrainingDatasetTest {

    private static final int CANCER_LABEL = 1;
    private static final int FIRST_ROW_INDEX = 0;
    private static final int SINGLE_ROW_COUNT = 1;
    private static final int TYPICAL_SAMPLE_SIZE = 1000;
    private static final int TRAINING_SET_ROW_COUNT = 8000;
    private static final int INVALID_ROW_COUNT = 0;
    private static final int ODD_RECORD_COUNT = 5;
    private static final int FIRST_MISSING_BMI_RECORD_INDEX = 10;
    private static final int EXPECTED_DEFAULT_BMI_CASE_COUNT = 9;
    private static final int EXPECTED_CONSTANT_AGE_CASE_COUNT = 4;

    private static final String EXPECTED_FIRST_TOY_CASE_ID = "100002";
    private static final String EXPECTED_SECOND_TOY_CASE_ID = "100003";

    private static final String BMI_FEATURE = "BMI";
    private static final String AGE_FEATURE = "Age";
    private static final String FAMILY_HISTORY_FEATURE = "Family_History";
    private static final String PHYSICAL_ACTIVITY_FEATURE = "Physical_Activity";
    private static final String TRAINING_CSV_HEADER = "Patient_ID,BMI,Age,Family_History,Cancer";

    // Bounds approximate 63.2% distinct indices (about 5,057 of 8,000), allowing for random variation.
    private static final int MIN_DISTINCT_TRAINING_SAMPLE = 4800;
    private static final int MAX_DISTINCT_TRAINING_SAMPLE = 5280;

    private static final double TOLERANCE = 1e-9;
    private static final double PURE_IMPURITY = 0.0;
    private static final double HALF_IMPURITY = 0.5;
    private static final double MIXED_IMPURITY = 0.48;
    private static final double EXPECTED_TOY_BMI = 29.0;
    private static final double EXPECTED_TOY_AGE = 52.5;
    private static final double EXPECTED_ODD_BMI = 24.0;
    private static final double EXPECTED_ODD_AGE = 50.0;
    private static final double BMI_RANGE_FOR_TOY_RECORDS = 16.0;
    private static final double BMI_RANGE_FOR_CONSTANT_AGE_RECORDS = 6.0;
    private static final double ZERO_SCORE = 0.0;
    private static final double MAX_NORMALIZED_SCORE = 1.0;
    private static final double EXPECTED_SECOND_TOY_SCORE = 2.0 / BMI_RANGE_FOR_TOY_RECORDS;
    private static final List<Double> EXPECTED_CONSTANT_AGE_SCORES = List.of(
            ZERO_SCORE,
            2.0 / BMI_RANGE_FOR_CONSTANT_AGE_RECORDS,
            4.0 / BMI_RANGE_FOR_CONSTANT_AGE_RECORDS,
            MAX_NORMALIZED_SCORE);

    private static final String EXPECTED_FAMILY_HISTORY = "No";
    private static final String EXPECTED_TIE_CATEGORY = "Low";

    private static final List<Integer> labelsPure = List.of(0, 0, 0, 0);
    private static final List<Integer> labelsHalf = List.of(0, 0, 1, 1);
    private static final List<Integer> labelsMixed = List.of(0, 0, 0, 1, 1);

    @TempDir
    Path tempDir;

    private TrainingDataset ds;
    private TrainingDataset dsTie;
    private DecisionTree decisionTree;

    @BeforeEach
    void setUp() {
        ds = new TrainingDataset(createSchema(), tempDir.resolve("model.dat"));
        dsTie = new TrainingDataset(createTieSchema(), tempDir.resolve("tie-model.dat"));
        decisionTree = new DecisionTree(OutcomeLabel.CANCER_NEGATIVE);
    }

    @Test
    void giniReturnsMinimumForPureLabels() {
        // One class only: 1 - (1.0^2) = 0.0.
        assertEquals(PURE_IMPURITY, decisionTree.gini(toOutcomeLabels(labelsPure)), TOLERANCE);
    }

    @Test
    void giniReturnsMaximumForEquallyFrequentClasses() {
        // Equal class proportions: 1 - (0.5^2 + 0.5^2) = 0.5.
        assertEquals(HALF_IMPURITY, decisionTree.gini(toOutcomeLabels(labelsHalf)), TOLERANCE);
    }

    @Test
    void giniReturnsExpectedImpurityForUnequalClassMix() {
        // Unequal class proportions: 1 - (0.6^2 + 0.4^2) = 0.48.
        assertEquals(MIXED_IMPURITY, decisionTree.gini(toOutcomeLabels(labelsMixed)), TOLERANCE);
    }

    @Test
    void bootstrapSampleReturnsZeroForSingleRow() {
        // The only valid index for a one-row dataset is 0.
        List<Integer> sample1 = ds.bootstrapSample(SINGLE_ROW_COUNT);

        assertEquals(List.of(FIRST_ROW_INDEX), sample1);
    }

    @Test
    void bootstrapSampleReturnsTypicalSizeWithValidRepeatedIndices() {
        // A 1,000-row sample contains valid indices and, with replacement, repeats an index.
        List<Integer> sample1000 = ds.bootstrapSample(TYPICAL_SAMPLE_SIZE);

        assertEquals(TYPICAL_SAMPLE_SIZE, sample1000.size());
        assertTrue(sample1000.stream()
                .allMatch(index -> index >= FIRST_ROW_INDEX && index < TYPICAL_SAMPLE_SIZE));
        assertTrue(numberOfDistinctIndices(sample1000) < TYPICAL_SAMPLE_SIZE);
    }

    @Test
    void bootstrapSampleReturnsExpectedDistinctCountForTrainingSetSize() {
        // About 63.2% of 8,000 indices are expected to be distinct in a bootstrap sample.
        List<Integer> sample8000 = ds.bootstrapSample(TRAINING_SET_ROW_COUNT);
        int distinctCount = numberOfDistinctIndices(sample8000);

        assertEquals(TRAINING_SET_ROW_COUNT, sample8000.size());
        assertTrue(distinctCount > MIN_DISTINCT_TRAINING_SAMPLE
                && distinctCount < MAX_DISTINCT_TRAINING_SAMPLE);
    }

    @Test
    void bootstrapSampleRejectsZeroRowCount() {
        // A dataset with no rows cannot produce a valid bootstrap sample.
        assertThrows(IllegalArgumentException.class, () -> ds.bootstrapSample(INVALID_ROW_COUNT));
    }

    @Test
    void consecutiveBootstrapSamplesAreIndependentDraws() {
        // Independent random draws should almost certainly produce different ordered samples.
        List<Integer> sample1000 = ds.bootstrapSample(TYPICAL_SAMPLE_SIZE);
        List<Integer> secondSample1000 = ds.bootstrapSample(TYPICAL_SAMPLE_SIZE);

        assertNotEquals(sample1000, secondSample1000);
    }

    @Test
    void computeReplacementValuesUsesMediansAndIgnoresMissingValues() {
        // Ten valid BMI values have median (28 + 30) / 2 = 29; sorted ages have median
        // (50 + 55) / 2 = 52.5, and Family_History is No for 7 records versus Yes for 5.
        List<PatientRecord> toyRecords = createToyRecords();
        Map<?, ?> replacements = computeReplacementValues(ds, toyRecords);

        assertEquals(EXPECTED_TOY_BMI,
                Double.parseDouble(replacementValue(replacements, BMI_FEATURE)), TOLERANCE);
        assertEquals(EXPECTED_TOY_AGE,
                Double.parseDouble(replacementValue(replacements, AGE_FEATURE)), TOLERANCE);
        assertEquals(EXPECTED_FAMILY_HISTORY,
                replacementValue(replacements, FAMILY_HISTORY_FEATURE));
    }

    @Test
    void computeReplacementValuesUsesMiddleValueForOddSizedRecords() {
        // The middle BMI is 24 and the middle sorted age is 50; four of five histories are No.
        List<PatientRecord> toyRecords = createToyRecords();
        List<PatientRecord> oddRecords = toyRecords.subList(0, ODD_RECORD_COUNT);
        Map<?, ?> replacements = computeReplacementValues(ds, oddRecords);

        assertEquals(EXPECTED_ODD_BMI,
                Double.parseDouble(replacementValue(replacements, BMI_FEATURE)), TOLERANCE);
        assertEquals(EXPECTED_ODD_AGE,
                Double.parseDouble(replacementValue(replacements, AGE_FEATURE)), TOLERANCE);
        assertEquals(EXPECTED_FAMILY_HISTORY,
                replacementValue(replacements, FAMILY_HISTORY_FEATURE));
    }

    @Test
    void computeReplacementValuesResolvesCategoryTiesBySchemaOrder() {
        // Each value occurs once, so the first schema category, Low, wins the tie.
        List<PatientRecord> tieRecords = List.of(
                new PatientRecord("111111", Map.of(PHYSICAL_ACTIVITY_FEATURE, "High"), null),
                new PatientRecord("111112", Map.of(PHYSICAL_ACTIVITY_FEATURE, "Low"), null),
                new PatientRecord("111113", Map.of(PHYSICAL_ACTIVITY_FEATURE, "Moderate"), null));
        Map<?, ?> replacements = computeReplacementValues(dsTie, tieRecords);

        assertEquals(EXPECTED_TIE_CATEGORY,
                replacementValue(replacements, PHYSICAL_ACTIVITY_FEATURE));
    }

    @Test
    void computeReplacementValuesRejectsFeatureWithNoValidValues() {
        // Both records have blank BMI values, so no replacement can be computed for BMI.
        List<PatientRecord> toyRecords = createToyRecords();
        List<PatientRecord> noBmiRecords = toyRecords.subList(
                FIRST_MISSING_BMI_RECORD_INDEX, toyRecords.size());

        IllegalArgumentException exception = assertThrows(IllegalArgumentException.class,
                () -> computeReplacementValues(ds, noBmiRecords));

        assertTrue(exception.getMessage().contains(BMI_FEATURE));
    }

    @Test
    void findSimilarCasesDefaultsToBmiAndExcludesSelectedAndIncompleteRecords() throws IOException {
        // BMI range is 38 - 22 = 16: 100002 matches at 0/16, then 100003 differs by 2/16.
        List<PatientRecord> toyRecords = createToyRecords();
        TrainingDataset dsSim = trainDataset(
                "similar-model.dat", "similar-training.csv", toyRecords);
        PatientRecord patient100001 = toyRecords.get(FIRST_ROW_INDEX);

        SimilarCaseResult result = dsSim.findSimilarCases(patient100001, List.of());

        assertEquals(EXPECTED_DEFAULT_BMI_CASE_COUNT, result.cases.size());
        assertEquals(List.of(BMI_FEATURE), result.featuresUsed);
        assertEquals(EXPECTED_FIRST_TOY_CASE_ID, result.cases.get(0).record.getRecordId());
        assertEquals(ZERO_SCORE, result.cases.get(0).differenceScore, TOLERANCE);
        assertEquals(EXPECTED_SECOND_TOY_CASE_ID, result.cases.get(1).record.getRecordId());
        assertEquals(EXPECTED_SECOND_TOY_SCORE, result.cases.get(1).differenceScore, TOLERANCE);
        assertTrue(result.cases.stream()
                .noneMatch(similarCase -> patient100001.getRecordId()
                        .equals(similarCase.record.getRecordId())));
    }

    @Test
    void findSimilarCasesDropsZeroRangeFeatureAndScoresUsingRemainingFeature() throws IOException {
        // Age has range 50 - 50 = 0 and is dropped; BMI differences 0, 2/6, 4/6, and 6/6
        // therefore remain the scores instead of being halved by the two requested features.
        List<PatientRecord> constantAgeRecords = createConstantAgeRecords();
        TrainingDataset dsConst = trainDataset(
                "constant-age-model.dat", "constant-age-training.csv", constantAgeRecords);
        PatientRecord patientConst = buildRecord("104005", "22.0", "50", "No");

        SimilarCaseResult result = dsConst.findSimilarCases(
                patientConst, List.of(BMI_FEATURE, AGE_FEATURE));

        assertEquals(EXPECTED_CONSTANT_AGE_CASE_COUNT, result.cases.size());
        assertEquals(List.of(BMI_FEATURE), result.featuresUsed);
        for (int i = 0; i < EXPECTED_CONSTANT_AGE_SCORES.size(); i++) {
            assertEquals(EXPECTED_CONSTANT_AGE_SCORES.get(i),
                    result.cases.get(i).differenceScore, TOLERANCE);
        }
    }

    private static int numberOfDistinctIndices(List<Integer> indices) {
        return new HashSet<>(indices).size();
    }

    private static Map<?, ?> computeReplacementValues(TrainingDataset dataset,
                                                       List<PatientRecord> records) {
        try {
            Method method = TrainingDataset.class.getDeclaredMethod(
                    "computeReplacementValues", List.class);
            method.setAccessible(true);
            Object result = method.invoke(dataset, records);
            if (result instanceof Map<?, ?> replacements) {
                return replacements;
            }
            throw new AssertionError("computeReplacementValues did not return a map.");
        } catch (InvocationTargetException exception) {
            Throwable cause = exception.getCause();
            if (cause instanceof RuntimeException runtimeException) {
                throw runtimeException;
            }
            throw new AssertionError("computeReplacementValues failed unexpectedly.", cause);
        } catch (ReflectiveOperationException exception) {
            throw new AssertionError("Could not invoke computeReplacementValues.", exception);
        }
    }

    private static String replacementValue(Map<?, ?> replacements, String feature) {
        Object value = replacements.get(feature);
        if (value instanceof String replacement) {
            return replacement;
        }
        throw new AssertionError("No string replacement value was returned for " + feature + ".");
    }

    private TrainingDataset trainDataset(String modelFileName, String trainingFileName,
                                         List<PatientRecord> records) throws IOException {
        Path trainingFile = tempDir.resolve(trainingFileName);
        List<String> lines = new ArrayList<>();
        lines.add(TRAINING_CSV_HEADER);
        for (PatientRecord record : records) {
            lines.add(String.join(",",
                    record.getRecordId(),
                    csvValue(record, BMI_FEATURE),
                    csvValue(record, AGE_FEATURE),
                    csvValue(record, FAMILY_HISTORY_FEATURE),
                    record.getOutcomeValue()));
        }
        Files.write(trainingFile, lines, StandardCharsets.UTF_8);

        TrainingDataset dataset = new TrainingDataset(
                createSchema(), tempDir.resolve(modelFileName));
        dataset.train(trainingFile.toFile());
        return dataset;
    }

    private static String csvValue(PatientRecord record, String feature) {
        String value = record.getValue(feature);
        return value == null ? "" : value;
    }

    private static List<PatientRecord> createToyRecords() {
        return List.of(
                buildRecord("100001", "22.0", "45", "No", "0"),
                buildRecord("100002", "22.0", "50", "No", "0"),
                buildRecord("100003", "24.0", "38", "Yes", "0"),
                buildRecord("100004", "26.0", "60", "No", "0"),
                buildRecord("100005", "28.0", "60", "No", "0"),
                buildRecord("100006", "30.0", "47", "Yes", "1"),
                buildRecord("100007", "32.0", "61", "Yes", "1"),
                buildRecord("100008", "34.0", "55", "No", "1"),
                buildRecord("100009", "36.0", "43", "Yes", "1"),
                buildRecord("100010", "38.0", "58", "Yes", "1"),
                buildRecord("100011", "", "49", "No", "0"),
                buildRecord("100012", "", "66", "No", "1"));
    }

    private static List<PatientRecord> createConstantAgeRecords() {
        return List.of(
                buildRecord("110001", "22.0", "50", "No", "0"),
                buildRecord("120002", "24.0", "50", "No", "0"),
                buildRecord("130003", "26.0", "50", "No", "1"),
                buildRecord("140004", "28.0", "50", "No", "1"));
    }

    private static PatientRecord buildRecord(String id, String bmi, String age,
                                             String familyHistory) {
        return buildRecord(id, bmi, age, familyHistory, null);
    }

    private static PatientRecord buildRecord(String id, String bmi, String age,
                                             String familyHistory, String outcome) {
        return new PatientRecord(id, Map.of(
                BMI_FEATURE, bmi,
                AGE_FEATURE, age,
                FAMILY_HISTORY_FEATURE, familyHistory), outcome);
    }

    private static List<OutcomeLabel> toOutcomeLabels(List<Integer> labels) {
        return labels.stream()
                .map(label -> label == CANCER_LABEL
                        ? OutcomeLabel.CANCER_POSITIVE
                        : OutcomeLabel.CANCER_NEGATIVE)
                .toList();
    }

    private static DatasetSchema createSchema() {
        List<String> featureOrder = List.of(BMI_FEATURE, AGE_FEATURE, FAMILY_HISTORY_FEATURE);
        Map<String, FeatureType> featureTypes = Map.of(
                BMI_FEATURE, FeatureType.NON_BINARY_NUMERICAL,
                AGE_FEATURE, FeatureType.NON_BINARY_NUMERICAL,
                FAMILY_HISTORY_FEATURE, FeatureType.BINARY);
        Map<String, List<String>> categoryOrder = Map.of(
                FAMILY_HISTORY_FEATURE, List.of("No", "Yes"));
        Map<String, Map<String, Integer>> encodingRules = Map.of(
                FAMILY_HISTORY_FEATURE, Map.of("No", 0, "Yes", 1));
        return new DatasetSchema(featureOrder, featureTypes, Map.of(), categoryOrder, encodingRules,
                "Patient_ID", "Cancer", Map.of(
                        "0", OutcomeLabel.CANCER_NEGATIVE,
                        "1", OutcomeLabel.CANCER_POSITIVE));
    }

    private static DatasetSchema createTieSchema() {
        List<String> featureOrder = List.of(PHYSICAL_ACTIVITY_FEATURE);
        Map<String, FeatureType> featureTypes = Map.of(
                PHYSICAL_ACTIVITY_FEATURE, FeatureType.CATEGORICAL);
        Map<String, List<String>> categoryOrder = Map.of(
                PHYSICAL_ACTIVITY_FEATURE, List.of("Low", "Moderate", "High"));
        Map<String, Map<String, Integer>> encodingRules = Map.of(
                PHYSICAL_ACTIVITY_FEATURE, Map.of("Low", 0, "Moderate", 1, "High", 2));
        return new DatasetSchema(featureOrder, featureTypes, Map.of(), categoryOrder, encodingRules,
                "Patient_ID", "Cancer", Map.of());
    }
}
