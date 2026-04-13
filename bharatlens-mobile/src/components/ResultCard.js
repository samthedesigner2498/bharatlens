import { View, Text, StyleSheet } from 'react-native';

export default function ResultCard({ label, value, icon, isWarning }) {
  return (
    <View style={[styles.card, isWarning && styles.warningCard]}>
      <Text style={styles.icon}>{icon}</Text>
      <View style={styles.content}>
        <Text style={[styles.label, isWarning && styles.warningLabel]}>{label}</Text>
        <Text style={[styles.value, isWarning && styles.warningValue]}>{value || '—'}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    flexDirection: 'row',
    backgroundColor: '#1E2D3D',
    borderRadius: 12,
    padding: 14,
    marginBottom: 10,
    alignItems: 'flex-start',
    borderWidth: 1,
    borderColor: '#2E4055',
  },
  warningCard: {
    backgroundColor: '#2D1E1E',
    borderColor: '#FF6B35',
  },
  icon: { fontSize: 20, marginRight: 12, marginTop: 2 },
  content: { flex: 1 },
  label: {
    fontSize: 11,
    color: '#4CAF8D',
    fontWeight: '700',
    textTransform: 'uppercase',
    letterSpacing: 0.8,
    marginBottom: 4,
  },
  warningLabel: { color: '#FF6B35' },
  value: { fontSize: 15, color: '#C8D8E8', lineHeight: 22 },
  warningValue: { color: '#FFB8A0' },
});
