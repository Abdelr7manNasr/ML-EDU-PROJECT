import 'dart:convert';

import 'package:http/http.dart' as http;

class PredictionService {
  PredictionService({required this.baseUrl});

  final String baseUrl;

  Future<String> predict(Map<String, dynamic> features) async {
    final response = await http.post(
      Uri.parse('$baseUrl/predict'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'features': features}),
    );

    if (response.statusCode != 200) {
      throw Exception('Prediction failed: ${response.body}');
    }

    final data = jsonDecode(response.body) as Map<String, dynamic>;
    return data['prediction'].toString();
  }
}
