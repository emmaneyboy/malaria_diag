package com.example.diagnose

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.TextView
import org.json.JSONException
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale

class MainActivity : Activity() {
    private var interpreter: Interpreter? = null
    private var scalerMean: FloatArray? = null
    private var scalerStd: FloatArray? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val ageInput = findViewById<EditText>(R.id.ageInput)
        val feverInput = findViewById<EditText>(R.id.feverInput)
        val headacheInput = findViewById<CheckBox>(R.id.headacheInput)
        val fatigueInput = findViewById<CheckBox>(R.id.fatigueInput)
        val chillsInput = findViewById<CheckBox>(R.id.chillsInput)
        val diagnoseButton = findViewById<Button>(R.id.diagnoseButton)
        val resultText = findViewById<TextView>(R.id.resultText)

        val modelError = loadModelAndScaler()
        if (modelError != null) {
            resultText.text = "Model unavailable: $modelError. Rebuild using GitHub Actions."
            resultText.setTextColor(Color.rgb(160, 35, 35))
            diagnoseButton.isEnabled = false
            return
        }
        diagnoseButton.isEnabled = true

        diagnoseButton.setOnClickListener {
            val age = ageInput.text.toString().toFloatOrNull()
            val feverTemp = feverInput.text.toString().toFloatOrNull()
            if (age == null || age !in 0f..120f) {
                resultText.text = "Enter an age from 0 to 120."
                return@setOnClickListener
            }
            if (feverTemp == null || feverTemp !in 30f..45f) {
                resultText.text = "Enter a temperature from 30 to 45 °C."
                return@setOnClickListener
            }

            val rawFeatures = floatArrayOf(
                age,
                feverTemp,
                if (headacheInput.isChecked) 1f else 0f,
                if (fatigueInput.isChecked) 1f else 0f,
                if (chillsInput.isChecked) 1f else 0f,
            )
            val means = scalerMean ?: return@setOnClickListener
            val stds = scalerStd ?: return@setOnClickListener
            val normalizedInput = Array(1) { FloatArray(rawFeatures.size) }
            for (index in rawFeatures.indices) {
                normalizedInput[0][index] = (rawFeatures[index] - means[index]) / stds[index]
            }

            val prediction = Array(1) { FloatArray(1) }
            try {
                interpreter?.run(normalizedInput, prediction)
                    ?: throw IllegalStateException("The model interpreter is not initialized.")
                val probability = prediction[0][0].coerceIn(0f, 1f)
                if (probability > 0.5f) {
                    resultText.text = String.format(
                        Locale.getDefault(),
                        "POSITIVE - %.0f%% - See a doctor",
                        probability * 100f,
                    )
                    resultText.setTextColor(Color.rgb(160, 35, 35))
                } else {
                    resultText.text = String.format(
                        Locale.getDefault(),
                        "NEGATIVE - %.0f%% confidence",
                        (1f - probability) * 100f,
                    )
                    resultText.setTextColor(Color.rgb(45, 80, 65))
                }
            } catch (error: RuntimeException) {
                resultText.text = "Unable to run the screening model: ${error.message ?: "unknown error"}"
                resultText.setTextColor(Color.rgb(160, 35, 35))
            }
        }
    }

    private fun loadModelAndScaler(): String? {
        return try {
            val modelBuffer = assets.open("diagnosis_model.tflite").use { input ->
                val modelBytes = input.readBytes()
                ByteBuffer.allocateDirect(modelBytes.size)
                    .order(ByteOrder.nativeOrder())
                    .apply {
                        put(modelBytes)
                        rewind()
                    }
            }
            val scalerJson = assets.open("scaler.json").bufferedReader().use { it.readText() }
            val scaler = JSONObject(scalerJson)
            val featureNames = scaler.getJSONArray("features")
            val means = scaler.getJSONArray("mean")
            val stds = scaler.getJSONArray("std")
            if (
                featureNames.length() != FEATURE_COUNT ||
                means.length() != FEATURE_COUNT ||
                stds.length() != FEATURE_COUNT
            ) {
                throw IllegalArgumentException("Scaler must contain five ordered feature values.")
            }

            val expectedFeatures = arrayOf("age", "fever_temp", "headache", "fatigue", "chills")
            val loadedMeans = FloatArray(FEATURE_COUNT)
            val loadedStds = FloatArray(FEATURE_COUNT)
            for (index in 0 until FEATURE_COUNT) {
                if (featureNames.getString(index) != expectedFeatures[index]) {
                    throw IllegalArgumentException("Scaler feature order does not match the app.")
                }
                loadedMeans[index] = means.getDouble(index).toFloat()
                loadedStds[index] = stds.getDouble(index).toFloat()
                if (!loadedMeans[index].isFinite() || !loadedStds[index].isFinite() || loadedStds[index] <= 0f) {
                    throw IllegalArgumentException("Scaler contains invalid normalization values.")
                }
            }

            interpreter = Interpreter(modelBuffer)
            scalerMean = loadedMeans
            scalerStd = loadedStds
            null
        } catch (error: IOException) {
            error.localizedMessage ?: "A model asset could not be read."
        } catch (error: JSONException) {
            error.localizedMessage ?: "The scaler asset is invalid."
        } catch (error: RuntimeException) {
            error.localizedMessage ?: "The model assets could not be loaded."
        }
    }

    override fun onDestroy() {
        interpreter?.close()
        interpreter = null
        super.onDestroy()
    }

    private companion object {
        const val FEATURE_COUNT = 5
    }
}
