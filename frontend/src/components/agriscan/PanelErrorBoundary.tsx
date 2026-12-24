import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

interface Props {
  children: ReactNode;
  title?: string;
  hint?: string;
  retryLabel?: string;
  fallback?: ReactNode;
}

interface State {
  hasError: boolean;
}

export class PanelErrorBoundary extends Component<Props, State> {
  override state: State = { hasError: false };

  static getDerivedStateFromError(): State {
    return { hasError: true };
  }

  override componentDidCatch(error: Error, info: ErrorInfo) {
    if (import.meta.env.DEV) {
      console.error("[PanelErrorBoundary]", error, info.componentStack);
    }
  }

  private handleReset = () => {
    this.setState({ hasError: false });
  };

  override render() {
    if (!this.state.hasError) {
      return this.props.children;
    }
    if (this.props.fallback) {
      return this.props.fallback;
    }

    return (
      <div
        role="alert"
        className="flex flex-col items-start justify-between gap-3 rounded-xl border border-border bg-surface-low p-4 text-xs"
      >
        <div className="flex items-start gap-2.5">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-status-uncertain" strokeWidth={1.5} />
          <div>
            <p className="font-semibold text-foreground">
              {this.props.title ?? "Panel could not render"}
            </p>
            <p className="mt-0.5 text-muted-foreground">
              {this.props.hint ?? "Your diagnostic workflow remains active. Retry loading this visualization."}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={this.handleReset}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-card px-3 py-1.5 text-xs font-semibold text-foreground hover:bg-accent"
        >
          <RefreshCw className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
          {this.props.retryLabel ?? "Reload panel"}
        </button>
      </div>
    );
  }
}
