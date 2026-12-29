import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';

function mockFetchSequence(
  handler: (url: string, init?: RequestInit) => Promise<Response> | Response
) {
  vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
    const url = typeof input === 'string' ? input : input.toString();
    return Promise.resolve(handler(url, init));
  });
}

describe('CardioAI Frontend', () => {
  beforeEach(() => {
    window.history.pushState({}, '', '/');
  });

  it('renders HomePage with academic warning and navigation links', async () => {
    mockFetchSequence((url) => {
      if (url === '/api/health') {
        return new Response(JSON.stringify({ status: 'ok', project: 'CardioAI' }), {
          status: 200,
        });
      }
      if (url === '/api/ml/metrics') {
        return new Response(
          JSON.stringify({
            model: 'Logistic Regression',
            dataset: 'UCI Heart Disease - Cleveland',
            evaluation: 'Independent test',
            train_size: 242,
            test_size: 61,
            threshold: 0.45,
            accuracy: 0.8525,
            precision: 0.8065,
            recall: 0.8929,
            f1: 0.8475,
            roc_auc: 0.9589,
            specificity: 0.8182,
            confusion_matrix: { tn: 27, fp: 6, fn: 3, tp: 25 },
            disclaimer: 'Prototype academique non valide cliniquement.',
          }),
          { status: 200 }
        );
      }
      return new Response('{}', { status: 404 });
    });

    render(<App />);

    expect(screen.getByText(/Information cardiovasculaire sourcée/i)).toBeInTheDocument();
    expect(screen.getByText(/Avertissement important — Prototype académique/i)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Ouvrir l’Assistant RAG/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Tester l’Analyse ML/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/API connectée · Auth OK/i)).toBeInTheDocument();
    });
  });

  it('distinguishes backend availability from 401 auth failure in header indicator', async () => {
    mockFetchSequence((url) => {
      if (url === '/api/health') {
        return new Response(JSON.stringify({ status: 'ok', project: 'CardioAI' }), { status: 200 });
      }
      if (url === '/api/ml/metrics') {
        return new Response(JSON.stringify({ detail: 'Invalid or missing API key.' }), {
          status: 401,
        });
      }
      return new Response('{}', { status: 404 });
    });

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/Backend actif · Clé API invalide/i)).toBeInTheDocument();
    });
  });

  it('handles RAG question submission, clickable citations, and supported=false safety messages', async () => {

    mockFetchSequence((url) => {
      if (url === '/api/health') {
        return new Response(JSON.stringify({ status: 'ok', project: 'CardioAI' }), { status: 200 });
      }
      if (url === '/api/chat/ask') {
        return new Response(
          JSON.stringify({
            question: 'Comment prévenir ?',
            answer: 'Adoptez une alimentation équilibrée et une activité physique [1].',
            supported: false,
            sources: [
              {
                reference: 1,
                source: 'Prevention of CVD.pdf',
                page: 12,
                excerpt: 'Regular physical activity reduces cardiovascular risk.',
                distance: 0.2145,
                rerank_score: 0.8912,
              },
            ],
            model_name: 'qwen2.5:7b',
            response_time: 14.32,
            disclaimer: 'Prototype academique. Ne remplace pas un avis medical.',
          }),
          { status: 200 }
        );
      }
      return new Response('{}', { status: 404 });
    });

    window.history.pushState({}, '', '/assistant');
    render(<App />);

    const input = screen.getByLabelText(/Votre question cardiovasculaire/i);
    fireEvent.change(input, { target: { value: 'Comment prévenir ?' } });
    fireEvent.click(screen.getByRole('button', { name: /Envoyer/i }));

    await waitFor(() => {
      expect(screen.getByText(/Adoptez une alimentation équilibrée/i)).toBeInTheDocument();
    });

    // Security/refusal banner for supported=false is visible
    expect(screen.getByText(/supported = false/i)).toBeInTheDocument();
    // Source card is displayed
    expect(screen.getByText('Prevention of CVD.pdf')).toBeInTheDocument();
    expect(screen.getByText(/Page 12/i)).toBeInTheDocument();

    // Clicking citation [1] does not throw and highlights source
    fireEvent.click(screen.getByRole('button', { name: '[1]' }));
  });

  it('validates ML form, loads fictive example, and displays experimental prediction', async () => {

    mockFetchSequence((url) => {
      if (url === '/api/health') {
        return new Response(JSON.stringify({ status: 'ok', project: 'CardioAI' }), { status: 200 });
      }
      if (url === '/api/ml/predict') {
        return new Response(
          JSON.stringify({
            prediction: 1,
            probability: 0.7661,
            threshold: 0.45,
            model_name: 'Logistic Regression',
            disclaimer: 'Prototype academique. Ce resultat ne constitue pas un diagnostic medical.',
          }),
          { status: 200 }
        );
      }
      return new Response('{}', { status: 404 });
    });

    window.history.pushState({}, '', '/analyse');
    render(<App />);

    // Submitting empty form triggers frontend validation
    fireEvent.click(screen.getByRole('button', { name: /Lancer la classification expérimentale/i }));
    expect(screen.getByText(/Âge requis/i)).toBeInTheDocument();

    // Load fictive example and submit
    fireEvent.click(screen.getByRole('button', { name: /Charger l’exemple fictif/i }));
    fireEvent.click(screen.getByRole('button', { name: /Lancer la classification expérimentale/i }));

    await waitFor(() => {
      expect(screen.getByText(/Classe positive \(1\)/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/76\.61 %/i)).toBeInTheDocument();
    expect(screen.getByText(/45 % \(0\.45\)/i)).toBeInTheDocument();
  });

  it('fetches and renders ML metrics on Performances page and handles 401 errors', async () => {
    mockFetchSequence((url) => {
      if (url === '/api/health') {
        return new Response(JSON.stringify({ status: 'ok', project: 'CardioAI' }), { status: 200 });
      }
      if (url === '/api/ml/metrics') {
        return new Response(
          JSON.stringify({
            model: 'Logistic Regression',
            dataset: 'UCI Heart Disease - Cleveland',
            evaluation: 'Independent test',
            train_size: 242,
            test_size: 61,
            threshold: 0.45,
            accuracy: 0.8525,
            precision: 0.8065,
            recall: 0.8929,
            f1: 0.8475,
            roc_auc: 0.9589,
            specificity: 0.8182,
            confusion_matrix: { tn: 27, fp: 6, fn: 3, tp: 25 },
            disclaimer: 'Prototype academique non valide cliniquement.',
          }),
          { status: 200 }
        );
      }
      return new Response('{}', { status: 404 });
    });

    window.history.pushState({}, '', '/performances');
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText('95.89 %')).toBeInTheDocument();
    });
    expect(screen.getByText('85.25 %')).toBeInTheDocument();
    expect(screen.getByText('27')).toBeInTheDocument();
    expect(screen.getByText(/Random Forest/i)).toBeInTheDocument();
  });

  it('renders Library and About pages with verified corpus and team info', async () => {
    mockFetchSequence((url) => {
      if (url === '/api/health') {
        return new Response(JSON.stringify({ status: 'ok', project: 'CardioAI' }), { status: 200 });
      }
      return new Response('{}', { status: 404 });
    });

    window.history.pushState({}, '', '/bibliotheque');
    const { unmount } = render(<App />);
    expect(screen.getByText(/Bibliothèque documentaire du RAG/i)).toBeInTheDocument();
    expect(screen.getByText('Prevention of CVD.pdf')).toBeInTheDocument();
    expect(screen.getByText('HeartAttacks&Stroke.pdf')).toBeInTheDocument();
    unmount();

    window.history.pushState({}, '', '/a-propos');
    render(<App />);
    expect(screen.getByText(/À propos de CardioAI — Groupe 3/i)).toBeInTheDocument();
    expect(screen.getByText('Saad')).toBeInTheDocument();
    expect(screen.getByText('Aymane')).toBeInTheDocument();
    expect(screen.getByText('Reda')).toBeInTheDocument();
    expect(screen.getByText('Bilal')).toBeInTheDocument();
    expect(screen.getByText('Yassir')).toBeInTheDocument();
  });
});
