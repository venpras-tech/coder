import { Component, type ErrorInfo, type ReactNode } from "react";
import "./ErrorBoundary.css";

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
}

/**
 * Last line of defence for the whole app. Without this, any render-time error
 * unmounts the React root and leaves a completely blank window. Show the actual
 * failure instead so it can be reported (or recovered from with a reload).
 */
export default class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Workspace render failed", error, info.componentStack);
  }

  private reset = () => this.setState({ error: null });

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;

    return (
      <div className="app-error-boundary" role="alert">
        <div className="app-error-card">
          <h1>The interface hit an error</h1>
          <p>
            The workspace could not render this view. The details below explain what failed;
            reloading usually clears it.
          </p>
          <pre>{error.message}</pre>
          {error.stack ? <pre className="app-error-stack">{error.stack}</pre> : null}
          <div className="app-error-actions">
            <button type="button" onClick={this.reset}>
              Try again
            </button>
            <button type="button" onClick={() => window.location.reload()}>
              Reload
            </button>
          </div>
        </div>
      </div>
    );
  }
}
