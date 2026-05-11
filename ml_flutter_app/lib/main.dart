import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() {
  runApp(const MlPredictionApp());
}

class MlPredictionApp extends StatelessWidget {
  const MlPredictionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'AI Prediction',
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.blue),
        scaffoldBackgroundColor: const Color(0xFFF6F8FC),
      ),
      home: const PredictionPage(),
    );
  }
}

class PredictionPage extends StatefulWidget {
  const PredictionPage({super.key});

  @override
  State<PredictionPage> createState() => _PredictionPageState();
}

class _PredictionPageState extends State<PredictionPage> {
  final _formKey = GlobalKey<FormState>();

  final _ageController = TextEditingController();
  final _salaryController = TextEditingController();
  final _experienceController = TextEditingController();
  final _apiUrlController =
      TextEditingController(text: 'http://10.0.2.2:8000');

  String _gender = 'Male';
  String _city = 'Cairo';
  String _education = 'Bachelor';
  String _jobType = 'Private';

  String? _prediction;
  String? _error;
  bool _loading = false;

  @override
  void dispose() {
    _ageController.dispose();
    _salaryController.dispose();
    _experienceController.dispose();
    _apiUrlController.dispose();
    super.dispose();
  }

  Future<void> _predict() async {
    if (!_formKey.currentState!.validate()) return;

    FocusScope.of(context).unfocus();

    setState(() {
      _loading = true;
      _prediction = null;
      _error = null;
    });

    final features = {
      'age': double.parse(_ageController.text),
      'salary': double.parse(_salaryController.text),
      'experience': double.parse(_experienceController.text),
      'gender': _gender,
      'city': _city,
      'education': _education,
      'job_type': _jobType,
    };

    try {
      final baseUrl =
          _apiUrlController.text.trim().replaceAll(RegExp(r'/+$'), '');

      final response = await http
          .post(
            Uri.parse('$baseUrl/predict'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'features': features}),
          )
          .timeout(const Duration(seconds: 15));

      final data = jsonDecode(response.body);

      if (response.statusCode != 200) {
        throw Exception(data['detail'] ?? 'Server error');
      }

      String result = data['prediction'].toString();

      if (result == '1') {
        result = 'Likely To Purchase';
      } else if (result == '0') {
        result = 'Not Likely To Purchase';
      }

      setState(() => _prediction = result);
    } catch (e) {
      String msg = 'Something went wrong';

      if (e.toString().contains('Socket')) {
        msg = 'Cannot connect to server';
      } else if (e.toString().contains('Timeout')) {
        msg = 'Request timeout';
      }

      setState(() => _error = msg);
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('AI Prediction Dashboard'),
        backgroundColor: Colors.white,
      ),
      body: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 800),
          child: ListView(
            padding: const EdgeInsets.all(16),
            children: [
              _ResultCard(prediction: _prediction, error: _error),

              const SizedBox(height: 12),

              Card(
                elevation: 0,
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Form(
                    key: _formKey,
                    child: Column(
                      children: [
                        TextFormField(
                          controller: _apiUrlController,
                          decoration: const InputDecoration(
                            labelText: 'API URL',
                            border: OutlineInputBorder(),
                          ),
                        ),
                        const SizedBox(height: 12),

                        _numField(_ageController, 'Age'),
                        _numField(_salaryController, 'Salary'),
                        _numField(_experienceController, 'Experience'),

                        const SizedBox(height: 12),

                        _dropdown('Gender', _gender, ['Male', 'Female'],
                            (v) => setState(() => _gender = v)),
                        _dropdown('City', _city,
                            ['Cairo', 'Giza', 'Alex'], (v) {
                          setState(() => _city = v);
                        }),
                        _dropdown('Education', _education,
                            ['HighSchool', 'Bachelor', 'Master'], (v) {
                          setState(() => _education = v);
                        }),
                        _dropdown('Job Type', _jobType,
                            ['Private', 'Government'], (v) {
                          setState(() => _jobType = v);
                        }),

                        const SizedBox(height: 20),

                        SizedBox(
                          width: double.infinity,
                          child: ElevatedButton.icon(
                            onPressed: _loading ? null : _predict,
                            icon: _loading
                                ? const SizedBox(
                                    height: 18,
                                    width: 18,
                                    child: CircularProgressIndicator(
                                        strokeWidth: 2),
                                  )
                                : const Icon(Icons.auto_graph),
                            label: Text(
                              _loading ? 'Predicting...' : 'Predict',
                            ),
                          ),
                        )
                      ],
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _numField(TextEditingController c, String label) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: TextFormField(
        controller: c,
        keyboardType: TextInputType.number,
        decoration: InputDecoration(
          labelText: label,
          border: const OutlineInputBorder(),
        ),
        validator: (v) =>
            v == null || v.isEmpty ? 'Required' : null,
      ),
    );
  }

  Widget _dropdown(String label, String value, List<String> items,
      Function(String) onChanged) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: DropdownButtonFormField<String>(
        value: value,
        decoration: InputDecoration(
          labelText: label,
          border: const OutlineInputBorder(),
        ),
        items: items
            .map((e) =>
                DropdownMenuItem(value: e, child: Text(e)))
            .toList(),
        onChanged: (v) => onChanged(v!),
      ),
    );
  }
}

class _ResultCard extends StatelessWidget {
  final String? prediction;
  final String? error;

  const _ResultCard({this.prediction, this.error});

  @override
  Widget build(BuildContext context) {
    final ok = prediction != null;

    if (prediction == null && error == null) {
      return const SizedBox();
    }

    return Card(
      color: ok ? Colors.green.shade50 : Colors.red.shade50,
      elevation: 0,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Row(
          children: [
            Icon(
              ok ? Icons.check_circle : Icons.error,
              color: ok ? Colors.green : Colors.red,
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Text(
                ok ? prediction! : error!,
                style: TextStyle(
                  fontWeight: FontWeight.bold,
                  color: ok ? Colors.green.shade800 : Colors.red.shade800,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}